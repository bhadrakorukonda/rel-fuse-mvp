# Results Snapshot

| Split               | Text | Fusion | Best Valid MRR | Best Test MRR | Run Dir                          |
|---------------------|------|--------|----------------|---------------|----------------------------------|
| Inductive (50%)     | ON   | concat | 0.7500         | 0.8750        | runs/inductive50_text_on         |
| Inductive (50%)     | OFF  | concat | 0.5000         | 0.7500        | runs/inductive50_text_off        |
| Transductive (std)  | ON   | concat | ~0.3333        | 0.8750        | runs/text_on                     |

**Takeaway:** Text features significantly improve generalization under inductive shift (held-out relations).
