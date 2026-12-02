import torch
import torch.nn.functional as F
import lightning as L
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassCohenKappa
from torchmetrics.classification import MulticlassConfusionMatrix
from .models.grading import EfficientNetB0Grader
from .models.attention_unet import AttentionUNet


class DRGradingModule(L.LightningModule):
    def __init__(self, num_classes=5, pretrained=True, learning_rate=3e-4, weight_decay=1e-4,
                 class_weights=None, dropout=0.3):
        super().__init__(); self.save_hyperparameters(ignore=["class_weights"])
        self.model=EfficientNetB0Grader(num_classes,pretrained,dropout)
        self.register_buffer("class_weights", class_weights if class_weights is not None else torch.ones(num_classes))
        self.train_acc=MulticlassAccuracy(num_classes=num_classes)
        self.val_acc=MulticlassAccuracy(num_classes=num_classes)
        self.val_f1=MulticlassF1Score(num_classes=num_classes,average="macro")
        self.val_kappa=MulticlassCohenKappa(num_classes=num_classes,weights="quadratic")
        self.val_cm=MulticlassConfusionMatrix(num_classes=num_classes)
    def forward(self,x): return self.model(x)
    def training_step(self,batch,batch_idx):
        x,y=batch; logits=self(x); loss=F.cross_entropy(logits,y,weight=self.class_weights)
        self.train_acc(torch.argmax(logits,1),y)
        self.log("train_loss",loss,on_step=True,on_epoch=True,prog_bar=True)
        self.log("train_acc",self.train_acc,on_step=False,on_epoch=True,prog_bar=True)
        return loss
    def validation_step(self,batch,batch_idx):
        x,y=batch; logits=self(x); loss=F.cross_entropy(logits,y,weight=self.class_weights); pred=logits.argmax(1)
        self.val_acc(pred,y); self.val_f1(pred,y); self.val_kappa(pred,y); self.val_cm(pred,y)
        self.log("val_loss",loss,on_step=False,on_epoch=True,prog_bar=True)
        self.log("val_acc",self.val_acc,on_step=False,on_epoch=True,prog_bar=True)
        self.log("val_macro_f1",self.val_f1,on_step=False,on_epoch=True,prog_bar=True)
        self.log("val_kappa",self.val_kappa,on_step=False,on_epoch=True,prog_bar=True)
    def configure_optimizers(self):
        opt=torch.optim.AdamW(self.parameters(),lr=self.hparams.learning_rate,weight_decay=self.hparams.weight_decay)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=0.2,patience=3)
        return {"optimizer":opt,"lr_scheduler":{"scheduler":sch,"monitor":"val_loss"}}


class SegmentationModule(L.LightningModule):
    def __init__(self, num_classes=4, learning_rate=1e-4, base_channels=32):
        super().__init__(); self.save_hyperparameters()
        self.model=AttentionUNet(num_classes=num_classes,base_channels=base_channels)
    def forward(self,x): return self.model(x)
    @staticmethod
    def dice_loss(logits, target, eps=1e-6):
        probs=torch.softmax(logits,dim=1); onehot=F.one_hot(target,num_classes=4).permute(0,3,1,2).float()
        probs=probs[:,1:]; onehot=onehot[:,1:]
        dims=(0,2,3); dice=(2*(probs*onehot).sum(dims)+eps)/(probs.sum(dims)+onehot.sum(dims)+eps)
        return 1-dice.mean()
    def _step(self,batch,stage):
        x,y=batch; logits=self(x); ce=F.cross_entropy(logits,y); loss=ce+self.dice_loss(logits,y)
        pred=logits.argmax(1)
        inter=((pred==y)&(y>0)).sum().float(); denom=(pred>0).sum().float()+(y>0).sum().float()
        dice=(2*inter+1e-6)/(denom+1e-6)
        self.log(f"{stage}_loss",loss,on_step=(stage=="train"),on_epoch=True,prog_bar=True)
        self.log(f"{stage}_lesion_dice_micro",dice,on_step=False,on_epoch=True,prog_bar=True)
        for class_id, class_name in [(1,"microaneurysm"),(2,"haemorrhage"),(3,"exudate")]:
            p=(pred==class_id); t=(y==class_id); tp=(p&t).sum().float()
            d=(2*tp+1e-6)/(p.sum().float()+t.sum().float()+1e-6)
            j=(tp+1e-6)/((p|t).sum().float()+1e-6)
            self.log(f"{stage}_dice_{class_name}",d,on_step=False,on_epoch=True)
            self.log(f"{stage}_iou_{class_name}",j,on_step=False,on_epoch=True)
        return loss
    def training_step(self,batch,batch_idx): return self._step(batch,"train")
    def validation_step(self,batch,batch_idx): self._step(batch,"val")
    def configure_optimizers(self): return torch.optim.AdamW(self.parameters(),lr=self.hparams.learning_rate)


class TemporalProgressionModule(L.LightningModule):
    """Training wrapper for same-patient baseline/follow-up progression classification."""
    def __init__(self, pretrained=True, learning_rate=1e-4, weight_decay=1e-4, embed_dim=256, num_heads=8):
        super().__init__(); self.save_hyperparameters()
        from .models.temporal import RetinaGuardTNet
        self.model=RetinaGuardTNet(pretrained=pretrained,embed_dim=embed_dim,num_heads=num_heads)
        from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassAUROC
        self.val_acc=MulticlassAccuracy(num_classes=2)
        self.val_f1=MulticlassF1Score(num_classes=2,average="macro")
        self.val_auroc=MulticlassAUROC(num_classes=2,average="macro")
    def forward(self,baseline,followup): return self.model(baseline,followup)
    def training_step(self,batch,batch_idx):
        b,f,y=batch; logits=self(b,f)["progression_logits"]; loss=F.cross_entropy(logits,y)
        self.log("train_loss",loss,on_step=True,on_epoch=True,prog_bar=True); return loss
    def validation_step(self,batch,batch_idx):
        b,f,y=batch; logits=self(b,f)["progression_logits"]; loss=F.cross_entropy(logits,y); probs=torch.softmax(logits,1); pred=probs.argmax(1)
        self.val_acc(pred,y); self.val_f1(pred,y); self.val_auroc(probs,y)
        self.log("val_loss",loss,on_step=False,on_epoch=True,prog_bar=True)
        self.log("val_acc",self.val_acc,on_step=False,on_epoch=True)
        self.log("val_macro_f1",self.val_f1,on_step=False,on_epoch=True,prog_bar=True)
        self.log("val_auroc",self.val_auroc,on_step=False,on_epoch=True)
    def configure_optimizers(self):
        opt=torch.optim.AdamW(self.parameters(),lr=self.hparams.learning_rate,weight_decay=self.hparams.weight_decay)
        return {"optimizer":opt,"lr_scheduler":{"scheduler":torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",patience=3),"monitor":"val_loss"}}
