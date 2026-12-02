import argparse
from .inference import (
    load_grading_model, load_segmentation_model,
    predict_grading, predict_lesion_overlay,
)


def launch(checkpoint: str, segmentation_checkpoint: str | None = None, image_size: int = 224):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the optional UI dependency with: pip install gradio") from exc
    model, device = load_grading_model(checkpoint)
    segmentation = None
    if segmentation_checkpoint:
        segmentation, seg_device = load_segmentation_model(segmentation_checkpoint, device)
        if seg_device != device:
            raise RuntimeError("Grading and segmentation models must use the same device")

    def predict(image):
        if image is None:
            return {}, None, ""
        scores, uncertainty = predict_grading(model, image, device, image_size=image_size, mc_samples=20)
        overlay = predict_lesion_overlay(segmentation, image, device) if segmentation is not None else None
        summary = (
            f"Predictive entropy: {uncertainty['predictive_entropy']:.4f}\n"
            f"Mutual information: {uncertainty['mutual_information']:.4f}\n"
            "Uncertainty is not a clinical confidence guarantee; calibrate on held-out data."
        )
        return scores, overlay, summary

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Retinal fundus image"),
        outputs=[
            gr.Label(num_top_classes=5, label="Five-grade DR model probabilities"),
            gr.Image(type="pil", label="Predicted lesion overlay (optional)", interactive=False),
            gr.Textbox(label="Uncertainty summary"),
        ],
        title="RetinaGuard – DR research prototype",
        description="Research/educational output only; not a clinical diagnosis. Lesion overlay requires a trained segmentation checkpoint.",
    )
    demo.launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--segmentation-checkpoint", default=None)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    launch(args.checkpoint, args.segmentation_checkpoint, args.image_size)
