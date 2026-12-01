---
name: wpt-model
description: Use before changing the network (its layers, attention, kernels, cache), the model folder it is shipped in, or how a model generates text.
---

# Working on the model

## The model only maps tokens to scores

The network turns token ids into next-token scores, and nothing more. The
loss belongs to training, sampling belongs to inference.

## One contract for the layers

What each layer computes, and how it is run, is stated in one place.
Training and inference both follow that contract to know what to do with
the weights, so the two never disagree about a layer. A change to a layer
starts with its contract.

## The model folder

- It carries its licenses and the credits of everything the model learned
  from, so anyone who has the model knows what it was trained on.
- The weights' format is not fixed: they must stay convertible to the
  formats other tools use.
