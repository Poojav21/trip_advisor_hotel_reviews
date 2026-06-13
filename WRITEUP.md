# Hotel Curator Prototype Writeup

## Problem framing
This prototype extracts structured quality signals from TripAdvisor hotel reviews and aggregates them to hotel-level tiers. The focus is on sentence-level attribute extraction, evidence surfacing, and defensible aggregation rather than maximizing accuracy.

## Attribute choice and schema
Chosen attributes:
- `wifi_quality` (sentiment)
- `cleanliness` (sentiment)
- `location_access` (factual)
- `safety_security` (mixed sentiment/factual)
- `staff_service` (sentiment)

Each attribute is modeled at the sentence level with a small label taxonomy. Sentiment attributes use `negative`, `neutral`, `positive`. Location accessibility uses `poor`, `unknown`, `excellent`.

## Labeling strategy
The notebook builds weak supervision labels using keyword matching plus polarity heuristics. This is a pragmatic choice given the lack of manual labels in the dataset and the need for a reproducible prototype. The result is a labeled sentence dataset suitable for model training.

## Modeling
The pipeline fine-tunes a distilBERT-based classifier for each attribute. Hotel-level splits are created using hotel separation to prevent leakage. Training decisions prioritize simplicity and interpretability.

## Aggregation and tiering
Sentence-level predictions are aggregated per hotel using simple scoring heuristics. Tier thresholds are defensible:
- `Elite` for scores >= 0.8
- `Superior` for scores >= 0.6
- `Premium` for scores >= 0.4
- `Fail` otherwise

Low-evidence hotels are handled implicitly by using counts and score normalization; explicit handling can be added by flagging hotels with few labeled sentences.

## Evidence
The system stores sentence-level predictions and can surface the top contributing sentences for any hotel and attribute.

## Limitations and next steps
- Weak supervision will introduce label noise; manual annotation or active learning would improve quality.
- The current aggregation logic is heuristic and should be calibrated on hotel-level ground truth.
- A more robust sentence splitter or an end-to-end span extraction model could improve precision.
- Future work could add a simple inference API or UI layer.
