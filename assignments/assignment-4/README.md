# Assignment 4: Context and Thinking Tokens in a Small LLM

**Submission date:** 11/24/2026

## Overview

This assignment uses Qwen3-0.6B to classify customer support messages into 27 intents. It compares few-shot prompting with LoRA fine-tuning and examines how message position and thinking tokens affect accuracy and processing cost.

## How to run the notebook

1. Open the assignment notebook in Google Colab.
2. Select **Runtime → Change runtime type** and choose a GPU.
3. Run the cells in order from top to bottom. The setup cell installs the required libraries.
4. Allow time for the few-shot experiments, fine-tuning, inbox tests, and thinking experiments to finish.
5. Save the notebook with all cell outputs before submitting it.

The fine-tuning cell saves the router in the Colab runtime as `router-lora`. If the runtime is restarted and those files are no longer available, rerun the earlier cells and fine-tuning before running the later experiments.

If the fine-tuning cell reports an incompatible `torchao` version, run `%pip uninstall -y torchao` in a code cell before retrying.

