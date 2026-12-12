# Data and execution boundaries

The synthetic path runs locally without external services. The stereo runner fetches four named files from the official Middlebury HTTPS origin; the optional monocular runner fetches three named files from one pinned Hugging Face model revision. Both verify recorded hashes before using the inputs. A hash mismatch should be investigated; do not update a hash merely to make a failed download pass.

No API keys, user accounts or private photo collections are required. The project does not provide an upload server or a safe parser for arbitrary hostile media. Keep untrusted large images, PFM files and model artifacts out of a privileged environment. The learned runner uses `safetensors`, strict loading and no remote-code execution option.

Raw data, generated output, credentials and weights are ignored by Git. Keep new experiments outside the retained `experiments/` tree. Report a suspected security issue privately to the repository owner with a minimal synthetic example; do not attach credentials or private photographs to an issue.
