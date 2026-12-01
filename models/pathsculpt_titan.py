import torch.nn.functional as F

from models.ktm import enable_ktm, ktm_importance, titan_token_weights
from models.pathsculpt_common import PathSculptBase, load_slide_encoder

# Revision of MahmoodLab/TITAN that KTM was validated against.
TITAN_REVISION = "dac6773d9961cfc75503440676ff157a2c6e8d2e"


class PATHSCULPT_TITAN(PathSculptBase):
    """
    PathSculpt on the frozen TITAN slide encoder (CONCH v1.5 patch features).

    The official ``MahmoodLab/TITAN`` weights are loaded from Hugging Face (or from
    ``encoder_name`` if given). With ``tome=True``, knowledge-guided token merging is
    attached to the loaded encoder at run time (see ``models/ktm.py``).
    """

    def __init__(
        self,
        input_dim=768,
        n_classes=2,
        ds_num=256,
        is_temp=1.0,
        concepts_path=None,
        n_ctx=4,
        tome=True,
        tome_ratio=0.2,
        encoder_name="MahmoodLab/TITAN",
        encoder_revision=TITAN_REVISION,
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
        self.model = load_slide_encoder(encoder_name, revision=encoder_revision)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.tome = tome
        if tome:
            enable_ktm(self.model, "titan", tome_ratio)

    def encode_slide(self, patch_features, coords, sampled_weights, patch_size_lv0):
        patch_size = self._patch_size_value(patch_size_lv0)
        # TITAN lays its tokens out over the patch grid; map the importance scores the same way.
        token_weights = titan_token_weights(patch_features, coords, patch_size, sampled_weights)
        with ktm_importance(self.model, token_weights):
            slide_embedding = self.model.encode_slide_from_patch_features(
                patch_features.unsqueeze(0),
                coords.unsqueeze(0),
                patch_size,
            )

        if isinstance(slide_embedding, tuple):
            slide_embedding = slide_embedding[0]
        slide_embedding = slide_embedding @ self.model.vision_encoder.proj
        return F.normalize(slide_embedding, dim=-1)
