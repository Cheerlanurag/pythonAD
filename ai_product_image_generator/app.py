# pyright: reportMissingImports=false
import os
from typing import List, Tuple, Optional

import gradio as gr
import base64
import io
from PIL import Image
import requests

# Lazy imports to avoid heavy startup until first generation
_PIPE = None
_DEVICE = None


def _get_device():
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    try:
        import torch
        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        _DEVICE = "cpu"
    return _DEVICE


def _load_pipeline(model_id: str = "runwayml/stable-diffusion-v1-5", use_fp16: bool = True):
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    import torch
    from diffusers import StableDiffusionPipeline

    device = _get_device()
    torch_dtype = torch.float16 if (use_fp16 and device == "cuda") else torch.float32

    try:
        _kwargs = {}
        if os.getenv("DISABLE_SAFETY_CHECKER") == "1":
            _kwargs["safety_checker"] = None
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            **_kwargs,
        )
        # Note: keeping safety_checker as default None per diffusers; set env to disable external safety if added.
        pipe = pipe.to(device)
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        _PIPE = pipe
        return pipe
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{model_id}'. You may need to accept the license on Hugging Face and login. Error: {e}"
        )


STYLE_TAGS = {
    "Studio": "studio lighting, seamless background, product render, shadow, soft light, high detail",
    "Transparent": "white background, isolated, cutout, shadow on floor, product showcase",
    "Lifestyle": "in-context, lifestyle scene, natural light, realistic, professional photo",
    "Flat Lay": "flat lay, top-down, clean background, product arrangement, minimalistic",
}


DEFAULT_NEGATIVE = (
    "low quality, blurry, noisy, artifacts, watermark, text, logo, nsfw, nude, disfigured, deformed, extra limbs"
)


def build_prompt(name: str, desc: str, style: str) -> str:
    base = (
        f"High-quality product photo of {name}. {desc}. "
        "professional product mockup, 8k, detailed, realistic, sharp focus, symmetrical composition"
    )
    style_tags = STYLE_TAGS.get(style, "")
    return f"{base}, {style_tags}".strip(", ")


def generate(
    name: str,
    description: str,
    style: str,
    guidance: float,
    steps: int,
    num_images: int,
    seed: int,
    negative: Optional[str],
    model_id: str,
    use_a1111: bool,
    a1111_base: str,
) -> Tuple[List, str]:
    if not name and not description:
        return [], "Enter a product name or description."

    negative_prompt = (negative or "").strip() or DEFAULT_NEGATIVE

    prompt = build_prompt(name.strip(), description.strip(), style)

    # Route to AUTOMATIC1111 if selected
    if use_a1111:
        try:
            url = a1111_base.rstrip("/") + "/sdapi/v1/txt2img"
            payload = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "steps": int(steps),
                "cfg_scale": float(guidance),
                "seed": int(seed) if isinstance(seed, (int, float)) and int(seed) >= 0 else -1,
                "n_iter": int(num_images),
                "batch_size": 1,
                "width": 512,
                "height": 512,
            }
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            imgs = []
            for b64 in data.get("images", [])[: num_images]:
                try:
                    img_bytes = base64.b64decode(b64.split(",")[-1])
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    imgs.append(img)
                except Exception:
                    continue
            if not imgs:
                return [], "A1111 API returned no images. Check API settings in AUTOMATIC1111."
            return imgs, f"Generated {len(imgs)} image(s) via AUTOMATIC1111."
        except Exception as e:
            return [], f"A1111 API error: {e}"

    device = _get_device()
    try:
        pipe = _load_pipeline(model_id=model_id, use_fp16=True)
        import torch

        generator = None
        if isinstance(seed, (int, float)) and int(seed) >= 0:
            generator = torch.Generator(device=device).manual_seed(int(seed))

        result = pipe(
            prompt=[prompt] * num_images,
            negative_prompt=[negative_prompt] * num_images,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            generator=generator,
        )
        images = getattr(result, "images", [])
        if not images:
            return [], "No images generated. Try adjusting steps or guidance."
        return images, f"Generated {len(images)} image(s) on {device}."
    except Exception as e:
        return [], f"Error: {e}"


def app():
    with gr.Blocks(title="AI Product Image Generator") as demo:
        gr.Markdown("# 🛍️ AI Product Image Generator\nGenerate product mockups from a name and description.")
        with gr.Row():
            name = gr.Textbox(label="Product name", placeholder="e.g., Smart Water Bottle")
            style = gr.Dropdown(label="Style", choices=list(STYLE_TAGS.keys()), value="Studio")
        description = gr.Textbox(label="Description", lines=3, placeholder="Key features, materials, color, brand vibe…")
        with gr.Row():
            use_a1111 = gr.Checkbox(label="Use AUTOMATIC1111 API (no local diffusers needed)", value=False)
            a1111_base = gr.Textbox(label="A1111 API base URL", value="http://127.0.0.1:7860", interactive=True)
        with gr.Row():
            model_id = gr.Dropdown(
                label="Model",
                choices=[
                    "runwayml/stable-diffusion-v1-5",
                    "stabilityai/stable-diffusion-2-1",
                ],
                value="runwayml/stable-diffusion-v1-5",
                info="First download is large (2–4 GB). Requires Hugging Face license acceptance.",
            )
            steps = gr.Slider(10, 50, value=25, step=1, label="Steps")
            guidance = gr.Slider(1.0, 12.0, value=7.5, step=0.5, label="Guidance scale")
        with gr.Row():
            num_images = gr.Slider(1, 4, value=1, step=1, label="Images")
            seed = gr.Number(value=-1, label="Seed (-1 = random)")
            negative = gr.Textbox(label="Negative prompt (optional)", value=DEFAULT_NEGATIVE)
        generate_btn = gr.Button("Generate", variant="primary")
        gallery = gr.Gallery(label="Output", columns=2, height=512)
        status = gr.Textbox(label="Status", interactive=False)

        generate_btn.click(
            fn=generate,
            inputs=[name, description, style, guidance, steps, num_images, seed, negative, model_id, use_a1111, a1111_base],
            outputs=[gallery, status],
        )

        gr.Examples(
            examples=[
                [
                    "Minimalist Desk Lamp",
                    "Matte black aluminum, warm LED glow, touch dimmer, modern aesthetic",
                    "Studio",
                    7.5,
                    25,
                    1,
                    42,
                    DEFAULT_NEGATIVE,
                    "runwayml/stable-diffusion-v1-5",
                ],
                [
                    "Eco Tote Bag",
                    "Recycled canvas, olive green, clean logo print, eco-friendly lifestyle brand",
                    "Lifestyle",
                    7.5,
                    25,
                    1,
                    -1,
                    DEFAULT_NEGATIVE,
                    "runwayml/stable-diffusion-v1-5",
                ],
            ],
            inputs=[name, description, style, guidance, steps, num_images, seed, negative, model_id, use_a1111, a1111_base],
        )

        gr.Markdown(
            """
            #### Notes
            - First run will download the model (~2–4 GB). If you see an auth error, accept the model license on Hugging Face and login.
            - Set env var `HF_HOME` to a drive with space if needed. GPU is recommended; CPU works but is slow.
            - You can disable safety checker by setting env var `DISABLE_SAFETY_CHECKER=1` (not recommended).
            - If you already run AUTOMATIC1111 with API enabled (http://127.0.0.1:7860), turn on the checkbox and this app will use it directly—no local torch/diffusers needed.
            """
        )

    return demo


if __name__ == "__main__":
    demo = app()
    demo.launch(server_name="localhost", server_port=7860, show_error=True)
