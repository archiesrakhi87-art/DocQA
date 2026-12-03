Embedder: `lsa`  |  chunks: 735  |  answerable questions: 32

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| bm25 | 0.406 | 0.656 | 0.688 | 0.750 | 0.529 | 0.583 |
| dense | 0.312 | 0.438 | 0.594 | 0.750 | 0.427 | 0.503 |
| hybrid | 0.344 | 0.625 | 0.656 | 0.750 | 0.488 | 0.552 |

Questions with no relevant chunk in the top 10:
- bm25: ['q02', 'q04', 'q07', 'q14', 'q18', 'q19', 'q24', 'q29']
- dense: ['q04', 'q07', 'q14', 'q19', 'q20', 'q26', 'q27', 'q29']
- hybrid: ['q04', 'q07', 'q14', 'q18', 'q19', 'q20', 'q26', 'q29']
