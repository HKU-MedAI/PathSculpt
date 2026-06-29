from models.pathsculpt_common import PathSculptBase, load_slide_encoder


class PATHSCULPT_PRISM(PathSculptBase):
    """
    PathSculpt-PRISM with differentiable Gumbel Top-K patch selection.

    The frozen slide encoder is loaded with Hugging Face transformers by default.
    Pass --encoder_name to use a local PRISM-compatible directory, including a
    custom ToMe-enabled encoder.
    """

    lda_mix_weight = 0.2

    def __init__(
        self,
        input_dim=2560,
        n_classes=2,
        ds_num=512,
        is_temp=1.0,
        concepts_path=None,
        n_ctx=0,
        tome=False,
        tome_ratio=0.4,
        encoder_name="paige-ai/Prism",
        conch_model_name="conch_ViT-B-16",
        conch_checkpoint=None,
        **kwargs,
    ):
        super().__init__(
            input_dim=input_dim,
            n_classes=n_classes,
            classifier_dim=1280,
            ds_num=ds_num,
            is_temp=is_temp,
            concepts_path=concepts_path,
            n_ctx=n_ctx,
            conch_model_name=conch_model_name,
            conch_checkpoint=conch_checkpoint,
            **kwargs,
        )
        config_updates = {"perceiver_config": {"tome": tome, "tome_ratio": tome_ratio}} if tome else None
        self.model = load_slide_encoder(encoder_name, config_updates=config_updates)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_slide(self, patch_features, coords, sampled_weights, patch_size_lv0):
        try:
            output = self.model.slide_representations(
                patch_features.unsqueeze(0),
                sampled_weights=sampled_weights,
            )
        except TypeError:
            output = self.model.slide_representations(patch_features.unsqueeze(0))

        if isinstance(output, dict):
            return output["image_embedding"]
        return output
