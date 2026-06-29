import torch.nn.functional as F

from models.pathsculpt_common import PathSculptBase, load_slide_encoder


class PATHSCULPT_TITAN(PathSculptBase):
    """
    PathSculpt-TITAN with differentiable Gumbel Top-K patch selection.

    The frozen slide encoder is loaded with Hugging Face transformers by default.
    Pass --encoder_name to use a local TITAN-compatible directory, including a
    custom ToMe-enabled encoder.
    """

    lda_mix_weight = 0.0

    def __init__(
        self,
        input_dim=768,
        n_classes=2,
        ds_num=256,
        is_temp=1.0,
        concepts_path=None,
        n_ctx=0,
        tome=False,
        tome_ratio=0.2,
        encoder_name="MahmoodLab/TITAN",
        conch_model_name="conch_ViT-B-16",
        conch_checkpoint=None,
        **kwargs,
    ):
        super().__init__(
            input_dim=input_dim,
            n_classes=n_classes,
            classifier_dim=768,
            ds_num=ds_num,
            is_temp=is_temp,
            concepts_path=concepts_path,
            n_ctx=n_ctx,
            conch_model_name=conch_model_name,
            conch_checkpoint=conch_checkpoint,
            **kwargs,
        )
        config_updates = {"vision_config": {"tome": tome, "tome_ratio": tome_ratio}} if tome else None
        self.model = load_slide_encoder(encoder_name, config_updates=config_updates)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_slide(self, patch_features, coords, sampled_weights, patch_size_lv0):
        patch_size = self._patch_size_value(patch_size_lv0)
        try:
            slide_embedding = self.model.encode_slide_from_patch_features(
                patch_features.unsqueeze(0),
                coords.unsqueeze(0),
                patch_size,
                sampled_weights=sampled_weights,
            )
        except TypeError:
            slide_embedding = self.model.encode_slide_from_patch_features(
                patch_features.unsqueeze(0),
                coords.unsqueeze(0),
                patch_size,
            )

        if isinstance(slide_embedding, tuple):
            slide_embedding = slide_embedding[0]

        if hasattr(self.model, "vision_encoder") and hasattr(self.model.vision_encoder, "proj"):
            slide_embedding = slide_embedding @ self.model.vision_encoder.proj
        return F.normalize(slide_embedding, dim=-1)
