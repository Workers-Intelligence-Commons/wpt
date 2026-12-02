"""Answer as the assistant: learn to write the assistant's turns of the
corpus's conversations (texts of kind conversation) tagged
`answer-as-assistant`, under by-part at a constant learning rate of
1e-4, without weight decay, with its early stop and no
average of its last states. The routers' balancing
biases stay as they are. Its method is assistant-tokens, the next-token
loss of the assistant's tokens; an order may give it another that learns
the same tokens: assistant-tokens-dft (each token's loss weighed by its
probability), assistant-tokens-neftune (noise on the input embeddings,
its setting alpha) or assistant-tokens-anchored (Anchored Learning, its
settings rounds, alpha and space; its epochs a multiple of rounds + 1)."""

METHOD = "assistant-tokens"
ENVIRONMENT = "conversations"
KINDS = ("conversation",)
PART = "finetune"  # the part of a corpus it reads (wpt_corpus.roles)
OPTIMIZER = {"name": "by-part", "settings": {"lr": 1e-4, "weight_decay": 0.0, "schedule": "constant", "patience": 10,
                                         "average_states": 0}}
LOCKED = ("balancing",)
SETTINGS = {"tag": "answer-as-assistant"}
