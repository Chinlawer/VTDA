# Acknowledgments

VTDA builds on **FILP-3D** (Xu et al.). The external checkout supplies the multi-view renderer and camera selector, DGCNN architecture, aligned ModelNet mesh sampler, and pretrained feature projection. Published VTDA checkpoints store learned adaptation state, text embeddings and class-level training statistics. The reader obtains the shared projection and the original pretrained backbones separately. [FILP-3D source](https://github.com/HIT-leaderone/FILP-3D/tree/bff67e85d11f3505c326e40bf4056891038c6db0)

**CLIP2Point** supplies the depth-image encoder checkpoint. **OpenAI CLIP** supplies the ViT-B/32 architecture and the text encoder. **PyTorch3D** implements differentiable rendering. Download these components from the original distributions and follow their terms. [CLIP2Point](https://github.com/tyhuang0428/CLIP2Point) · [CLIP](https://github.com/openai/CLIP) · [PyTorch3D](https://github.com/facebookresearch/pytorch3d)

The sparse connection selection in ViA builds on the score-based subnetwork selection of **Forget-free Continual Learning with Winning Subnetworks** (Kang et al., NeurIPS 2022). VTDA uses a fixed active-connection budget, instance-dependent multimodal fusion and protection of selected alignment weights across sessions.

The split manifests reference ShapeNet55, aligned ModelNet40, ScanObjectNN and Sydney Urban Objects by their object filenames. Researchers obtain the datasets under the original providers' terms. This repository's MIT license covers the VTDA software. Third-party software, datasets and pretrained resources retain their respective terms.
