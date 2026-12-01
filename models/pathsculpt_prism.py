from models.ktm import enable_ktm, ktm_importance
from models.pathsculpt_common import PathSculptBase, load_slide_encoder

# Revision of paige-ai/Prism that KTM was validated against.
PRISM_REVISION = "b5ef311e78a0811c71ecf618f6f7140e9ebb5fc6"


class PATHSCULPT_PRISM(PathSculptBase):
    """
    PathSculpt on the frozen PRISM slide aggregator (Virchow patch features).

    The official ``paige-ai/Prism`` weights are loaded from Hugging Face (or from
    ``encoder_name`` if given). With ``tome=True``, knowledge-guided token merging is
    attached to the Perceiver at run time (see ``models/ktm.py``).
    """

    def __init__(
        self,
        input_dim=2560,
        n_classes=2,
        ds_num=256,
        is_temp=1.0,
        concepts_path=None,
        n_ctx=4,
        tome=True,
        tome_ratio=0.2,
        encoder_name="paige-ai/Prism",
        encoder_revision=PRISM_REVISION,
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
        # Small-normal classifier head initialisation for PRISM (std = 0.01).
        self.classifier.weight.data.normal_(mean=0.0, std=0.01)
        self.classifier.bias.data.zero_()

        self.model = load_slide_encoder(encoder_name, revision=encoder_revision)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.tome = tome
        if tome:
            enable_ktm(self.model, "prism", tome_ratio)

    def encode_slide(self, patch_features, coords, sampled_weights, patch_size_lv0):
        with ktm_importance(self.model, sampled_weights):
            output = self.model.slide_representations(patch_features.unsqueeze(0))
        return output["image_embedding"]
