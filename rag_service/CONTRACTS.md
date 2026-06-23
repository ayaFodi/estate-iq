# RAG Service — HTTP Contract

Port `8002`. Communicates only over HTTP using the JSON contracts below. Retrieves the
most similar past listings from ChromaDB and returns a short, grounded insight generated
by Llama.cpp.

The service also exposes `GET /health` returning `{ "status": "ok", "service": "rag" }`.

---

### `POST /query`

Request:

```json
{ "description": "<property listing text>" }
```

Response:

```json
{
  "similar_listings": [
    {
      "id": "L101",
      "summary": "3 room apartment in Tel Aviv with balcony, parking, elevator.",
      "property_type": "apartment",
      "location": "Tel Aviv",
      "price": "2,150,000",
      "rooms": 3,
      "size_sqm": 78,
      "features": "balcony, parking, elevator, renovated kitchen",
      "similarity_score": 0.92
    }
  ],
  "insight": "The closest retrieved comparable is [L101]..."
}
```

Field semantics:

| Field                       | Type            | Meaning                                                                 |
| --------------------------- | --------------- | ----------------------------------------------------------------------- |
| `description` (request)     | string          | The incoming listing text to find comparables for.                      |
| `similar_listings`          | array           | Top-k most similar past listings from the vector store (k from config). |
| `similar_listings[].id`     | string          | Identifier of the retrieved past listing.                               |
| `similar_listings[].summary` | string          | Compact listing summary returned instead of the full raw description.   |
| `similar_listings[].property_type` | string \| null | Retrieved listing property type.                                  |
| `similar_listings[].location` | string \| null | Retrieved listing location.                                             |
| `similar_listings[].price`  | string \| null  | Retrieved listing price as stored.                                      |
| `similar_listings[].rooms`  | number \| null  | Number of rooms, when applicable.                                       |
| `similar_listings[].size_sqm` | number \| null | Listing size in square meters, when available.                         |
| `similar_listings[].features` | string \| null | Comma-separated key features.                                          |
| `similar_listings[].similarity_score` | number \| null | Normalized similarity score from 0 to 1 (higher = more similar). |
| `insight`                   | string          | Short insight grounded ONLY in the retrieved listings + the description, citing listing IDs and inventing nothing. |

If all retrieved matches are below `min_similarity_score`, the service returns:

```json
{
  "similar_listings": [],
  "insight": "No sufficiently similar listings were found."
}
```

`top_k`, `min_similarity_score`, and the embedding/LLM settings are configured in
[config/settings.yml](config/settings.yml), with environment variable overrides for EC2/Docker.
