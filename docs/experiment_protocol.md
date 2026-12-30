# Experiment protocol

## Research question

Does task-specific lightweight adaptation improve a small pretrained language
model's held-out IT ticket routing? What quality/latency trade-offs arise
when we batch label candidates and apply dynamic INT8 weights?

## Data and leakage

Five balanced classes: access, billing, security, hardware, software.
The synthetic dataset contains 50 distinct train scenarios, 15 validation
scenarios and 20 test scenarios; each is wrapped in multiple support-ticket
formats. Group IDs, normalized text uniqueness and data hash are validated.
Group-disjoint splits prevent direct reuse of the same scenario between splits.
The synthetic problem is simpler than real IT routing, and wrappers are shared
across splits; uncertainty is greater than the nominal sample count implies.

## Training

Teacher forcing computes loss only on the expected label and EOS token; prompt
and padding positions are masked. Base weights are frozen; LoRA updates attention
query, key, value and output projections. AdamW updates only trainable parameters.
Gradients are accumulated and normalized by supervised-token count, including
partial final accumulations. The saved adapter corresponds to the lowest
validation cross-entropy epoch. No test labels are consulted.

QLoRA uses a 4-bit NF4 base and double quantization, gradient checkpointing,
LoRA adapters and the same training procedure. CUDA and bitsandbytes are required.

## Matched evaluation

Baseline and learned-adapter variants receive identical prompts and candidate
sequences. The prediction is the candidate category with maximum mean
log-probability of its tokens. EOS is used during supervised training but not
included in the classification score.

The CPU quantization control is the merged FP32 model. Dynamic INT8 replaces
Linear weights, so total serialized-state savings will be smaller than the
theoretical fourfold ratio of FP32 and INT8 for any single eligible weight.
The benchmark size is obtained by saving the state dictionary to a temporary
file, not by measuring loaded process memory. GPU peak allocated bytes are
reported only on CUDA. CPU latency includes Python/tokenization and inference
but excludes loading and warmup. Report p95 nearest rank, p50 median and throughput
as total measured tickets divided by summed measured prediction time.

## Follow-up work

1. Execute full-data CPU or GPU LoRA, then assess all 100 held-out tickets.
2. On a supported single CUDA GPU, train QLoRA and run matched NF4 baseline vs
   QLoRA. Control seed, split, steps, base checkpoint, and prompt.
3. Repeat experiments across multiple seeds; use scenario-level resampling rather
   than treating every paraphrase as independent.
4. Add an independently collected non-sensitive ticket dataset with human-reviewed
   labels. Do not include proprietary employer or patient data.
5. Compare GPU memory and time under matched LoRA/QLoRA settings; do not infer GPU
   savings from CPU INT8 state sizes.
6. Publish code, model card and a live demonstration only after reporting actual
   results and disclosing limitations.
