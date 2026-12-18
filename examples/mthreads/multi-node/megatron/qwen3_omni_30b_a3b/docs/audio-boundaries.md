# Pack each audio sample once

The audio encoder takes concatenated features and one length per utterance. For a window of 50 it divides each utterance into 100-frame chunks. The original padding operation copies each chunk separately. Two utterances of 56,009 frames each produce 1,122 copies per microbatch. Most of these are adjacent in both source and destination.

## Mapping

Use the batch maximum length capped at twice the encoder window as the chunk width. Give each sample a contiguous interval of whole chunks in a zero-filled tensor. Copy the full sample to its interval in a single operation. The tail is already zero. Start the next utterance at the next chunk boundary. Restore the original shape and strides with a view and transpose. Only tail rows can contain padding. The encoder's convolution, attention and backward are unchanged.

The cache key includes the ordered tuple of lengths, both windows, the device and the integer dtype. The bounded cache holds up to eight entries with offsets and integer tensors. It reuses the installed encoder's own functions for valid output indices and cumulative sequence lengths. Every batch still reads the current lengths and copies the current features. No hidden states, input values or gradients are cached. A tensor version check rejects mutation of cached metadata.

## Scope and rollback

Use the pinned training example with MUSA tensors, a 50-frame encoder window and feature inputs that do not require gradients. The wrapper keeps the original path for evaluation, caller-provided boundaries and unsupported inputs. All workers should use the same recipe.

```bash
export QWEN_AUDIO_BOUNDARIES=1
bash launch_hosts.sh hostfile
```

The first two eligible calls per worker compare values, strides and dtypes against the original padding, chunk lengths, valid indices and cumulative lengths. At shutdown examine QWEN_AUDIO_BOUNDARIES. For the fixed 20-step fixture expect 640 calls on each first-stage rank, two checks and a single metadata construction. Distinct valid lengths should cause additional constructions. Check the fallback count, step time, losses, gradient norms and memory. Restore QWEN_AUDIO_BOUNDARIES=0 and start a fresh job to disable this optimization.

## 中文说明

先清零整批缓冲区，每条音频只写入一次。末块补零，下一条样本从新块开始。复用长度和窗口决定的整数索引，每个微批仍读取当前长度和特征。前两次按原实现逐项检查值、类型和步幅。只有音频输入特征无需梯度时才启用，音频编码器权重仍然训练。该功能默认关闭，不依赖专家通信或末层压缩。
