"""Uniform wrapper around the vision-language backbones used in the paper.

Every backbone exposes:
    preprocess(PIL.Image) -> tensor
    encode_image(pixel_tensor) -> [B, D] (un-normalised) features
    encode_text(list[str])     -> [T, D] (un-normalised) features
"""

import torch

OPEN_CLIP_MODELS = {
    # name in this repo : (open_clip architecture, pretrained tag)
    "ViT-B-32": ("ViT-B-32", "openai"),
    "RN50": ("RN50", "openai"),
    "ViT-L-14": ("ViT-L-14", "laion2b_s32b_b82k"),
}
BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
HF_MODELS = {"ALIGN": "kakaobrain/align-base", "AltCLIP": "BAAI/AltCLIP"}

ALL_MODELS = list(OPEN_CLIP_MODELS) + ["BiomedCLIP"] + list(HF_MODELS)


class VLM:
    def __init__(self, name, family, model, preprocess, text_fn, image_fn, device):
        self.name, self.family = name, family
        self.model, self._preprocess = model, preprocess
        self._text_fn, self._image_fn = text_fn, image_fn
        self.device = device

    def preprocess(self, img):
        return self._preprocess(img)

    @torch.no_grad()
    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        return self._image_fn(pixels.to(self.device))

    @torch.no_grad()
    def encode_text(self, texts) -> torch.Tensor:
        return self._text_fn(list(texts))


def load_model(name: str, device, model_path: str = None) -> VLM:
    """Load a backbone by name. ``model_path`` optionally points to a local HF snapshot."""
    if name in OPEN_CLIP_MODELS or name == "BiomedCLIP":
        import open_clip

        if name == "BiomedCLIP":
            model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
            tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_ID)
            family = "open_clip"
        else:
            arch, tag = OPEN_CLIP_MODELS[name]
            model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
            tokenizer = open_clip.get_tokenizer(arch)
            family = "open_clip"
        model = model.to(device).eval()
        return VLM(
            name, family, model, preprocess,
            text_fn=lambda t: model.encode_text(tokenizer(t).to(device)),
            image_fn=model.encode_image,
            device=device,
        )

    if name in HF_MODELS:
        if name == "ALIGN":
            from transformers import AlignModel as M, AlignProcessor as P
        else:
            from transformers import AltCLIPModel as M, AltCLIPProcessor as P
        src = model_path or HF_MODELS[name]
        local = model_path is not None
        model = M.from_pretrained(src, local_files_only=local).to(device).eval()
        processor = P.from_pretrained(src, local_files_only=local)

        def preprocess(img):
            return processor.image_processor(img, return_tensors="pt")["pixel_values"].squeeze(0)

        def text_fn(texts):
            inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
            return model.get_text_features(**inputs)

        return VLM(name, "hf", model, preprocess, text_fn,
                   image_fn=lambda px: model.get_image_features(pixel_values=px), device=device)

    raise ValueError(f"Unknown model '{name}'. Choose from {ALL_MODELS}.")


def l2n(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


@torch.no_grad()
def extract_embeddings(vlm: VLM, loader) -> torch.Tensor:
    """L2-normalised image embeddings in loader order (loader must not shuffle / drop)."""
    embs = [l2n(vlm.encode_image(batch[0])).float().cpu() for batch in loader]
    embs = torch.cat(embs, 0)
    if embs.shape[0] != len(loader.dataset):
        raise ValueError("Embedding loader must use shuffle=False and drop_last=False.")
    return embs
