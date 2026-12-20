# Deep Learning Sequence Modeling: Mamba (Selective State-Space Models)

Technical research synthesis and architectural presentation on **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** (Gu & Dao, 2023/2024), examining how input-dependent selection mechanisms and hardware-aware parallel scans achieve $O(L)$ scaling versus Transformer $O(L^2)$ attention.

## Relevance to Real-Time Fraud & AML Streams
Long-horizon financial transaction histories (card sequences, multi-week account flows, and multi-hop audit trails) suffer from quadratic attention bottlenecks in standard Transformers. Selective State-Space Models (SSMs) provide a promising deep learning foundation for streaming transaction encoders with constant per-step inference state.

## Artifacts
- `Mamba_TSIS_1_Page_Summary.pdf` — Concise 1-page architectural & mathematical digest
- `Mamba_TSIS_Presentation.pdf` — Full technical presentation covering S4 vs. Mamba, selective scan mechanics, hardware-aware IO optimization, and benchmarks
