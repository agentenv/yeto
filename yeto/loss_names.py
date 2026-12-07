"""Names of the built-in losses (:mod:`yeto.losses`), without importing torch.

The CLI validates ``--loss-function`` and prints its help from this tuple, so a
control machine that only runs ``yeto sandbox`` (or any other torch-free
subcommand) never imports torch.
"""

LOSS_FUNCTIONS = ("cross_entropy", "importance_sampling", "ppo", "cispo", "dro", "flow_matching")
