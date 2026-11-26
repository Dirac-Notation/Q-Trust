#!/bin/bash
# Section 2 (Figure 1, Table 1, Section 2.4) and Appendix G (Table G.1): Llama-3.1-8B on 315 sampled LongBench prompts
# (the first 20 prompts of each task, middle-truncated to 8K tokens, prompts under 1K tokens dropped).
# Table 1 also uses Qwen2.5-7B and Mistral-7B-v0.3. Every capture is split over $GPUS.
source "$(dirname "$0")/common.sh"
O=experiments/observation
shards $O/capture_iota.py --out runs/iota_llama3-8b                                 # iota of every document query
for m in $MODELS; do shards $O/capture_link.py --model "$m" --out "runs/link_$m"; done  # Table 1
shards $O/intervene.py --design quartile   --out runs/intervene_quartile            # Figure 1b
shards $O/intervene.py --design percentile --out runs/intervene_percentile          # Section 2.4
shards $O/intervene.py --design weights    --out runs/intervene_weights             # Section 2.4
for d in raw value outpert; do                                                      # Appendix G
  shards $O/intervene.py --design quartile --iota_def $d --out runs/intervene_quartile_$d
  shards $O/intervene.py --design weights  --iota_def $d --out runs/intervene_weights_$d
done

python $O/analyze_iota.py runs/iota_llama3-8b                                       # Sections 2.2 and 2.3
python $O/analyze_link.py runs/link_llama3-8b runs/link_qwen2 runs/link_mistral-7b-v03   # Table 1, Section 2.4
for d in quartile percentile weights; do python $O/analyze_intervene.py --design $d runs/intervene_$d; done
for d in raw value outpert; do
  python $O/analyze_intervene.py --design quartile runs/intervene_quartile_$d
  python $O/analyze_intervene.py --design weights  runs/intervene_weights_$d
done
python $O/fig_infoquery.py --iota runs/iota_llama3-8b --quartile runs/intervene_quartile --out figures/fig_infoquery.pdf
