"""
Simple FastAPI server for hotel attribute inference.
Loads weak labels from the notebook and serves hotel tiers + evidence.
"""
import json
import pandas as pd
from collections import Counter, defaultdict
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, List

app = FastAPI(
    title="Hotel Attribute API",
    description="Extract structured attribute signals from TripAdvisor reviews",
    version="1.0"
)


# Load weak labels and compute hotel aggregates
try:
    weak_label_df = pd.read_csv('artifacts/labeled_sentence_sample.csv')
    print(f"Loaded {len(weak_label_df)} labeled sentences from artifacts/labeled_sentence_sample.csv")
except Exception as e:
    print(f"Warning: Could not load labeled_sentence_sample.csv: {e}")
    weak_label_df = pd.DataFrame()

# Pydantic response models
class EvidenceItem(BaseModel):
    sentence: str
    label: str

class AttributeEvidence(BaseModel):
    hotel_id: str
    tiers: Dict[str, str]
    evidence: Dict[str, List[EvidenceItem]]
    timestamp: str

class HotelList(BaseModel):
    hotels: List[str]



# Define attributes and tier thresholds
ATTRIBUTES = {
    'wifi_quality': {'labels': ['negative', 'neutral', 'positive']},
    'cleanliness': {'labels': ['negative', 'neutral', 'positive']},
    'location_access': {'labels': ['poor', 'unknown', 'excellent']},
    'safety_security': {'labels': ['negative', 'neutral', 'positive']},
    'staff_service': {'labels': ['negative', 'neutral', 'positive']},
}


def weak_sentiment_label(sentence):
    """Label a sentence with weak sentiment."""
    SENTIMENT_PATTERNS = {
        'positive': ['good', 'great', 'excellent', 'amazing', 'fast', 'friendly', 'clean', 'helpful', 'safe', 'secure', 'comfortable', 'convenient'],
        'negative': ['bad', 'poor', 'slow', 'terrible', 'dirty', 'rude', 'unsafe', 'noisy', 'worst', 'difficult', 'hard'],
    }
    lower = sentence.lower()
    if any(word in lower for word in SENTIMENT_PATTERNS['positive']):
        return 'positive'
    if any(word in lower for word in SENTIMENT_PATTERNS['negative']):
        return 'negative'
    return 'neutral'


def weak_location_label(sentence):
    """Label a sentence with location sentiment."""
    lower = sentence.lower()
    if any(token in lower for token in ['not near', 'far', 'difficult to reach']):
        return 'poor'
    if any(token in lower for token in ['near', 'close to', 'walking distance', 'minutes', 'station', 'airport']):
        return 'excellent'
    return 'unknown'

def bucket_tier(score):
    """Map score to tier."""
    if score >= 0.8:
        return 'Elite'
    if score >= 0.6:
        return 'Superior'
    if score >= 0.4:
        return 'Premium'
    return 'Fail'

def compute_hotel_tiers(hotel_name):
    """Compute attribute tiers for a hotel from weak labels."""
    tiers = {}
    evidence = {}
    
    for attr in ATTRIBUTES:
        # Get sentences mentioning this attribute
        attr_records = weak_label_df[weak_label_df[attr].notna()] if attr in weak_label_df.columns else pd.DataFrame()
        
        if len(attr_records) == 0:
            # Fallback: use weak labeling on all sentences for this hotel
            hotel_records = weak_label_df[weak_label_df['hotel_name'] == hotel_name] if 'hotel_name' in weak_label_df.columns else pd.DataFrame()
            if len(hotel_records) == 0:
                tiers[attr] = 'Unknown'
                evidence[attr] = []
                continue
            
            labels = []
            for _, row in hotel_records.iterrows():
                sent = row['sentence']
                if attr == 'location_access':
                    label = weak_location_label(sent)
                else:
                    label = weak_sentiment_label(sent)
                labels.append(label)
            
            label_counts = Counter(labels)
            total = len(labels)
            score = (label_counts.get('positive', 0) + label_counts.get('excellent', 0)) / max(total, 1)
            tiers[attr] = bucket_tier(score)
            
            # Top 3 evidence sentences for this attribute
            evidence_sents = [
                {'sentence': row['sentence'], 'label': weak_sentiment_label(row['sentence']) if attr != 'location_access' else weak_location_label(row['sentence'])}
                for _, row in hotel_records.head(3).iterrows()
            ]
            evidence[attr] = evidence_sents
        else:
            # Use pre-computed labels if available
            hotel_subset = attr_records[attr_records['hotel_name'] == hotel_name] if 'hotel_name' in attr_records.columns else pd.DataFrame()
            if len(hotel_subset) > 0:
                label_counts = Counter(hotel_subset[attr])
                total = len(hotel_subset)
                score = (label_counts.get('positive', 0) + label_counts.get('excellent', 0)) / max(total, 1)
                tiers[attr] = bucket_tier(score)
                evidence[attr] = [
                    {'sentence': row['sentence'], 'label': row[attr]}
                    for _, row in hotel_subset.head(3).iterrows()
                ]
            else:
                tiers[attr] = 'Unknown'
                evidence[attr] = []
    
    return tiers, evidence

# FastAPI Routes
@app.get("/")
async def serve_dashboard():
    """Serve the dashboard HTML."""
    with open('dashboard.html', 'r', encoding='utf-8') as f:
        return HTMLResponse(content=f.read())

@app.get("/api/hotels", response_model=HotelList)
async def list_hotels():
    """List all hotels."""
    if len(weak_label_df) == 0:
        return HotelList(hotels=[])
    
    hotels = weak_label_df['hotel_name'].unique().tolist() if 'hotel_name' in weak_label_df.columns else []
    return HotelList(hotels=hotels[:50])  # Limit to first 50

@app.get("/api/hotels/{hotel_id}/attributes")
async def get_hotel_attributes(hotel_id: str):
    """Get tiers and evidence for a specific hotel."""
    tiers, evidence = compute_hotel_tiers(hotel_id)
    
    # Convert evidence dict to match response model
    evidence_converted = {}
    for attr, items in evidence.items():
        evidence_converted[attr] = [
            EvidenceItem(sentence=item['sentence'], label=item['label'])
            for item in items
        ]
    
    return {
        'hotel_id': hotel_id,
        'tiers': tiers,
        'evidence': evidence_converted,
        'timestamp': pd.Timestamp.now().isoformat()
    }

if __name__ == '__main__':
    import uvicorn
    print("Starting Hotel Attribute API server on http://localhost:8000")
    print("Open http://localhost:8000 in your browser to view the dashboard")
    print("API docs: http://localhost:8000/docs")
    uvicorn.run(app, host='127.0.0.1', port=8000, log_level='info')
