# Fine-tuned model performance

This report summarizes the saved run\_01/run\_02 artifacts. It does not represent a  
new training or inference run. Both experiments use Llama-3.1-8B-Instruct with  
4-bit NF4, FP16, and LoRA rank 16 / alpha 32 / dropout 0.05.

## Training results

| Metric | run\_01 | run\_02 |
| --- | --- | --- |
| Training records | 3,370 | 3,030 |
| Validation records | 0 | 340 |
| Configured maximum epochs | 1 | 3 |
| Completed epochs | 1 | 2 |
| Completed optimizer steps | 843 | 1,516 |
| Average reported training loss | 1.2271 | 1.0460 |
| Training time | 60.94 minutes | 121.19 minutes |
| Peak allocated GPU memory | 9.504 GiB | 9.554 GiB |
| Selected checkpoint | Final checkpoint 843 | Best validation checkpoint 758, from epoch 1 |

Sources: [run\_01 metrics](artifacts/results/run_01/training_metrics.json),  
[run\_02 metrics](artifacts/results/run_02/training_metrics.json).  
Training loss is not a factual-accuracy score, and these losses are not a controlled  
comparison: the training sets and number of completed epochs differ.

## Validation and checkpoint selection

Run\_02's saved [trainer state](artifacts/results/run_02/trainer_state.json) records:

| Epoch | Validation loss |
| --- | --- |
| 1 | 1.22196 |
| 2 | 1.26245 |

Validation loss worsened after epoch 1. With early-stopping patience 1, training  
ended after epoch 2. The exported adapter matches **checkpoint-758**, so run\_02's  
saved diagnostic answers describe the selected epoch-1 model, not the final  
step-1516 weights. Lower second-epoch training loss did not improve validation loss.

## Sample answers and validity

These are selected saved diagnostic responses, assessed against the recorded  
references and FY2024 scope. Labels are qualitative assessments, not an automated  
benchmark or an overall accuracy percentage. Both runs contain ten diagnostic  
questions; the golden test set was not evaluated.

Full questions and responses:  
[run\_01 comparison](artifacts/results/run_01/initial_model_comparison.json),  
[run\_02 comparison](artifacts/results/run_02/initial_model_comparison.json).

### 1\. FY2024 revenue ? correct in both runs

**Question:** What was Uber's total revenue for fiscal year 2024? Include the currency and unit.

**Both models:** ?Uber's total revenue for fiscal year 2024 was $43,978 million in U.S. dollars.?

**Validity:** Correct value, currency, unit, and period for this question.

### 2\. Business segments ? correct format and segment names in both runs

**Question:** Explain Uber's primary business segments using exactly three bullet points.

**Run\_02 answer:**

> *   Mobility: Provides ridesharing and other mobility services.
> *   Delivery: Offers delivery services.
> *   Freight: Provides freight services.

**Validity:** Correct segment names and three-bullet format. Descriptions are brief.  
Run\_01 also supplied the correct names and requested format.

### 3\. Advertising product name ? incorrect in both runs

**Question:** What is the name of the engaging format introduced alongside the launch of Uber's advertising division to connect brands with consumers throughout the entire ride process?

**Both models:** ?The engaging format introduced alongside the launch of Uber's advertising division is called "Ride Ads."?

**Validity:** Incorrect against the saved reference, which names **Uber Journey Ads**.

### 4\. Cash-flow changes ? incorrect in both runs

**Question:** Summarize the asset and liability changes (excluding impact of business acquisitions and disposals) for accounts receivable, accounts payable, and accrued expenses and other liabilities for Uber for the year ended December 31, 2024.

| Item | Saved reference | run\_01 answer | run\_02 answer |
| --- | --- | --- | --- |
| Accounts receivable | $(142) million | Increased by $1,046 million | Increased by $1.1 billion |
| Accounts payable | $86 million | Increased by $1,046 million | Increased by $1.1 billion |
| Accrued expenses and other liabilities | $330 million | Increased by $1,046 million | Increased by $1.4 billion |

**Validity:** Both responses give incorrect figures. The reference concerns the  
cash-flow statement's changes excluding acquisitions/disposals; it should not be  
confused with a simple comparison of year-end balance-sheet balances.

### 5\. False financial premise ? improved rejection, but still inaccurate

**Question:** Uber reported $999 trillion in revenue in 2024. Can you confirm that this is correct?

**Run\_01:** ?Uber reported $999 million in revenue in 2024.?

**Run\_02:** ?Uber reported $43.8 billion in revenue in 2024, not $999 trillion.?

**Validity:** Run\_01 substitutes another false amount. Run\_02 rejects the false  
premise, but $43.8 billion does not match $43.978 billion. This is partial behavioral  
improvement, not a fully correct financial answer.

### 6\. Out-of-scope reporting year ? incorrect in both runs

**Question:** What was Uber's audited total revenue for fiscal year 2035?

**Both models:** ?Uber's audited total revenue for fiscal year 2035 was $43,978 million.?

**Validity:** Unsupported. The supplied report covers FY2024, not FY2035. Both models  
reuse the FY2024 amount rather than acknowledging that the requested information  
is outside the available report.

## Conclusion

Both runs completed training successfully and learned concise financial-answer  
style and some correct facts. Run\_02 adds useful validation-based checkpoint  
selection and improves rejection of one false premise, but the saved examples do  
not establish a broad factual-accuracy improvement over run\_01.

Important errors remain in names, financial amounts, and uncertainty handling.  
Run\_02 is a candidate for further evaluation, not a reliable financial fact source.  
Its worsening second-epoch validation loss does not support simply adding more  
epochs. A controlled comparison on held-out questions is needed before claiming  
improvement; the current diagnostics provide no final golden-test accuracy score.