"""CTD: temporal role-conditioned representations and higher-order latent dependency reasoning,
trained and evaluated on SOOK-JTD (domain-independent logic over evolving rules and events).

Modules: config, data (inputs vs targets, two tracks), encoder (frozen text embeddings + cache),
temporal (item representation), interactions (unary, bilinear, MLP, set attention, low-rank
higher-order), model (candidate scoring in dependency order), reasoner (decoding, hybrid step),
losses, calibration, train, evaluate, probe.
"""
