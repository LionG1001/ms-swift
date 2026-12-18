"""Install a post-vote layout change only between complete training steps."""
from qwen_runtime import VERIFY_WARMUP


def make_promotion(patch_small, split_cache, use_mate, eligible, checking, get_weights, counts):

    promoted_weights = set()

    def promote(layer):
        # Invoked after all old activations and gradient views were consumed.
        dispatch = layer.token_dispatcher
        if dispatch._qwen_physical:
            return False
        if (not patch_small or split_cache is None or not use_mate or hasattr(dispatch, '_qwen_slots')
                or not eligible(layer)):
            raise RuntimeError('Expected a calibrated physical EP4 warmup layer')
        dispatch._qwen_physical = True
        for proj in (layer.experts.linear_fc1, layer.experts.linear_fc2):
            key = get_weights(proj)[-1].data_ptr()
            if key in promoted_weights:
                raise RuntimeError('Projections must not alias')
            promoted_weights.add(key)
            if VERIFY_WARMUP:
                checking[key] = 4
        counts['promoted'] += 1
        return True

    return promote
