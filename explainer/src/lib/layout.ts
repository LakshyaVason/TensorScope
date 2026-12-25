// The steps of one decoder layer, in the order they are computed.
export const ORDER = ['embed', 'norm', 'qkv', 'rope', 'scores', 'softmax', 'weighted', 'heads', 'add_attn', 'mlp', 'layer_out'] as const;
export type NodeId = (typeof ORDER)[number];
