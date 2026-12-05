"""Image pins and mount paths of a Brev VM."""

import sys

from docs_over_priors.hf_jobs.stages import HALO_IMAGE
from docs_over_priors.vllm_sampling import VLLM_IMAGE

VOLUME_MOUNT = "/mnt/halo"

if __name__ == "__main__":
    sys.stdout.write(f"{HALO_IMAGE}\n{VLLM_IMAGE}\n")
