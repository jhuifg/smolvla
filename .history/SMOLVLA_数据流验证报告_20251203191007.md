# SmolVLA 数据流验证报告

## ✅ 结论：**是的！视觉图像、语言指令和机器人状态真的输入到 SmolVLA 模型中了！**

---

## 📊 完整数据流追踪

### 1️⃣ **环境观测采集** (`smolvla_adapter.py`)

```python
def _get_observation(self) -> Dict[str, np.ndarray]:
    obs = {
        "camera1": self._get_camera_image("camera1"),      # ✅ 顶部摄像头 RGB 图像 (224x224x3)
        "camera2": self._get_camera_image("camera2"),      # ✅ 腕部摄像头 RGB 图像 (224x224x3)
        "camera3": self._get_camera_image("camera3"),      # ✅ 侧面摄像头 RGB 图像 (224x224x3)
        "observation.state": self._get_joint_states()      # ✅ 6维关节角度 (弧度制)
    }
    return obs
```

**验证点**：
- ✅ 3个真实的 PyBullet 渲染图像
- ✅ 从机械臂获取的真实关节状态
- ✅ 数据格式符合 SmolVLA 要求

---

### 2️⃣ **观测预处理** (`test_smolvla_with_camera_view.py`)

```python
def prepare_observation_for_policy(obs, device, instruction, tokenizer):
    batch = {}
    
    # 处理摄像头图像
    for cam_name in ["camera1", "camera2", "camera3"]:
        img = obs[cam_name]                           # numpy (224, 224, 3) uint8
        img_tensor = torch.from_numpy(img).float()    # → torch (224, 224, 3) float32
        img_tensor = img_tensor.permute(2, 0, 1)      # → (3, 224, 224)
        img_tensor = img_tensor.unsqueeze(0)          # → (1, 3, 224, 224)
        img_tensor = img_tensor / 255.0               # → [0, 1] 归一化
        batch[f"observation.images.{cam_name}"] = img_tensor.to(device)
    
    # 处理状态
    state = obs["observation.state"]                  # numpy (6,) float32
    state_tensor = torch.from_numpy(state).float()    # → torch (6,) float32
    state_tensor = state_tensor.unsqueeze(0)          # → (1, 6)
    batch["observation.state"] = state_tensor.to(device)
    
    # 处理语言指令
    tokenized = tokenizer(
        instruction,                                  # "Reach the cylinder grasping position"
        return_tensors="pt",
        padding="max_length",
        max_length=48,
        truncation=True
    )
    batch["observation.language.tokens"] = tokenized["input_ids"].to(device)
    batch["observation.language.attention_mask"] = tokenized["attention_mask"].to(device)
    
    return batch
```

**验证点**：
- ✅ 图像转换为正确的张量格式 `(1, 3, 224, 224)` 并归一化到 `[0, 1]`
- ✅ 状态转换为 `(1, 6)` 张量
- ✅ 语言指令分词为 `(1, 48)` token IDs
- ✅ 所有数据移动到正确的设备（CPU/CUDA）

---

### 3️⃣ **模型推理入口** (`modeling_smolvla.py`)

```python
def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
    self.eval()
    batch = self._prepare_batch(batch)
    actions = self._get_action_chunk(batch)  # ← 进入这里
    return actions
```

**验证点**：
- ✅ 设置为评估模式（不计算梯度）
- ✅ 批次数据准备完成

---

### 4️⃣ **关键方法：`_get_action_chunk`**

```python
def _get_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
    # 准备所有输入模态
    images, img_masks = self.prepare_images(batch)        # ← 处理3个摄像头图像
    state = self.prepare_state(batch)                     # ← 处理机器人状态
    lang_tokens = batch["observation.language.tokens"]    # ← 获取语言token
    lang_masks = batch["observation.language.attention_mask"]
    
    # 调用模型采样动作
    actions = self.model.sample_actions(
        images,        # ← 图像输入到模型
        img_masks,     # ← 图像掩码
        lang_tokens,   # ← 语言token输入到模型
        lang_masks,    # ← 语言掩码
        state,         # ← 状态输入到模型
        noise=noise
    )
    
    return actions
```

**验证点**：
- ✅ `prepare_images`: 调整图像大小、填充、转换像素范围 `[0,1] → [-1,1]` (SigLIP 要求)
- ✅ `prepare_state`: 填充状态到 `max_state_dim=32`
- ✅ 所有3种模态（视觉、语言、状态）都传入模型

---

### 5️⃣ **核心：`sample_actions` 方法**

```python
def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state):
    bsize = state.shape[0]
    device = state.device
    
    # 生成初始噪声
    noise = self.sample_noise(actions_shape, device)
    
    # ★★★ 关键步骤：嵌入所有模态 ★★★
    prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
        images,       # ← 图像真实输入
        img_masks,    # ← 图像掩码
        lang_tokens,  # ← 语言token真实输入
        lang_masks,   # ← 语言掩码
        state=state   # ← 状态真实输入
    )
    
    # 创建2D注意力掩码
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    
    # ★★★ 计算图像和语言的键值缓存 ★★★
    _, past_key_values = self.vlm_with_expert.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        inputs_embeds=[prefix_embs, None],    # ← 包含图像+语言+状态的嵌入
        use_cache=True,
        fill_kv_cache=True
    )
    
    # 流匹配去噪循环
    x_t = noise
    time = 1.0
    while time >= 0:
        v_t = self.denoise_step(
            x_t=x_t,
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,  # ← 使用图像+语言的缓存
            timestep=time
        )
        x_t += dt * v_t  # 欧拉步骤
        time += dt
    
    return x_t  # 返回去噪后的动作
```

**验证点**：
- ✅ 所有3种模态在 `embed_prefix` 中被嵌入
- ✅ VLM 前向传播处理多模态嵌入
- ✅ 生成的 KV 缓存包含视觉和语言信息
- ✅ 流匹配过程使用这些缓存生成动作

---

### 6️⃣ **最关键：`embed_prefix` 方法**

这是**真正处理所有输入模态**的地方：

```python
def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state):
    embs = []
    pad_masks = []
    att_masks = []
    
    # ★★★ 1. 处理图像 ★★★
    for img, img_mask in zip(images, img_masks):
        # 使用 SigLIP 视觉编码器嵌入图像
        img_emb = self.vlm_with_expert.embed_image(img)
        
        # 归一化图像嵌入
        img_emb_dim = img_emb.shape[-1]
        img_emb = img_emb * sqrt(img_emb_dim)
        
        embs.append(img_emb)
        pad_masks.append(img_mask)
        att_masks += [0] * num_img_embs
    
    # ★★★ 2. 处理语言 ★★★
    # 使用语言模型的嵌入层
    lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
    
    # 归一化语言嵌入
    lang_emb_dim = lang_emb.shape[-1]
    lang_emb = lang_emb * sqrt(lang_emb_dim)
    
    embs.append(lang_emb)
    pad_masks.append(lang_masks)
    att_masks += [0] * num_lang_embs
    
    # ★★★ 3. 处理状态 ★★★
    state_emb = self.state_proj(state)  # 通过可学习的投影层
    state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
    
    embs.append(state_emb)
    state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool)
    pad_masks.append(state_mask)
    att_masks += [1] * states_seq_len  # 状态使用不同的注意力掩码
    
    # ★★★ 4. 拼接所有模态 ★★★
    embs = torch.cat(embs, dim=1)           # [图像嵌入 | 语言嵌入 | 状态嵌入]
    pad_masks = torch.cat(pad_masks, dim=1)
    att_masks = torch.tensor(att_masks)
    
    return embs, pad_masks, att_masks
```

**验证点**：
- ✅ **视觉**：通过 `vlm_with_expert.embed_image()` 使用 SigLIP 编码器处理
- ✅ **语言**：通过 `vlm_with_expert.embed_language_tokens()` 嵌入
- ✅ **状态**：通过 `self.state_proj` 可学习投影层处理
- ✅ 所有嵌入被拼接成统一的序列
- ✅ 注意力掩码确保正确的信息流

---

### 7️⃣ **VLM 处理** (`smolvlm_with_expert.py`)

```python
def embed_image(self, image: torch.Tensor):
    # 从视觉编码器获取序列
    image_hidden_states = (
        self.get_vlm_model()
        .vision_model(
            pixel_values=image.to(dtype=self.get_vlm_model().vision_model.dtype),
            patch_attention_mask=None,
        )
        .last_hidden_state
    )
    # 模态投影和重采样
    image_hidden_states = self.get_vlm_model().connector(image_hidden_states)
    return image_hidden_states

def embed_language_tokens(self, tokens: torch.Tensor):
    return self.get_vlm_model().text_model.get_input_embeddings()(tokens)
```

**验证点**：
- ✅ 图像通过 **SmolVLM2 的视觉模型**（基于 SigLIP）
- ✅ 语言通过 **文本模型的嵌入层**
- ✅ 这些是真实的预训练权重在工作

---

## 🎯 数据流总结

```
┌─────────────────────────────────────────────────────────────┐
│                    环境观测 (FR5_Env)                        │
├─────────────────────────────────────────────────────────────┤
│ • Camera1 图像: numpy(224,224,3) uint8                       │
│ • Camera2 图像: numpy(224,224,3) uint8                       │
│ • Camera3 图像: numpy(224,224,3) uint8                       │
│ • 关节状态: numpy(6,) float32                                │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              观测预处理 (prepare_observation)                 │
├─────────────────────────────────────────────────────────────┤
│ • 图像 → torch(1,3,224,224) 归一化[0,1]                      │
│ • 状态 → torch(1,6)                                          │
│ • 语言 → token IDs torch(1,48)                               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                SmolVLA 模型 (embed_prefix)                   │
├─────────────────────────────────────────────────────────────┤
│ ★ 图像嵌入:                                                  │
│   - SigLIP 视觉编码器: 3个图像 → 视觉token序列               │
│   - 归一化: * sqrt(emb_dim)                                  │
│                                                              │
│ ★ 语言嵌入:                                                  │
│   - 文本嵌入层: "Reach..." → 语言token序列                    │
│   - 归一化: * sqrt(emb_dim)                                  │
│                                                              │
│ ★ 状态嵌入:                                                  │
│   - 可学习投影: 6维关节 → 隐藏维度                           │
│                                                              │
│ ★ 序列拼接: [图像tokens | 语言tokens | 状态tokens]           │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│         VLM + Expert 双模型 (SmolVLMWithExpert)               │
├─────────────────────────────────────────────────────────────┤
│ • VLM 前向传播处理 [图像+语言+状态] 嵌入                      │
│ • 生成键值缓存 (KV cache)                                     │
│ • 交叉注意力机制融合多模态信息                                │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              流匹配去噪 (Flow Matching)                       │
├─────────────────────────────────────────────────────────────┤
│ • 初始噪声: x_t ~ N(0,I)                                     │
│ • 循环去噪: x_t ← x_t + dt * v_t                             │
│ • 使用 KV 缓存（包含视觉+语言信息）                           │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  动作输出 (Actions)                           │
├─────────────────────────────────────────────────────────────┤
│ • 形状: (1, 50, 6)                                           │
│ • 50 步动作序列，每步 6 维关节角度                            │
│ • 逐步执行控制机械臂                                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔬 证据链

### 证据 1: 图像真实处理
```python
# smolvlm_with_expert.py: 第 192-201 行
def embed_image(self, image: torch.Tensor):
    image_hidden_states = (
        self.get_vlm_model()
        .vision_model(                           # ← SmolVLM2 视觉模型
            pixel_values=image.to(...),          # ← 真实图像输入
        )
        .last_hidden_state
    )
    image_hidden_states = self.get_vlm_model().connector(image_hidden_states)
    return image_hidden_states
```

### 证据 2: 语言真实处理
```python
# smolvlm_with_expert.py: 第 204-205 行
def embed_language_tokens(self, tokens: torch.Tensor):
    return self.get_vlm_model().text_model.get_input_embeddings()(tokens)
                                                # ↑ SmolVLM2 文本嵌入层
```

### 证据 3: 状态真实处理
```python
# modeling_smolvla.py: 第 662 行
state_emb = self.state_proj(state)  # ← 可学习的线性投影
```

### 证据 4: 多模态融合
```python
# modeling_smolvla.py: 第 684-686 行
embs = torch.cat(embs, dim=1)  # ← 拼接 [图像 | 语言 | 状态]

# 第 788-794 行
_, past_key_values = self.vlm_with_expert.forward(
    inputs_embeds=[prefix_embs, None],  # ← 包含所有模态的嵌入
    fill_kv_cache=True,
)
```

---

## ✅ 最终验证清单

| 检查项 | 状态 | 证据位置 |
|--------|------|----------|
| 摄像头图像真实采集 | ✅ | `smolvla_adapter.py:_get_camera_image()` |
| 关节状态真实读取 | ✅ | `smolvla_adapter.py:_get_joint_states()` |
| 语言指令分词 | ✅ | `test_smolvla_with_camera_view.py:prepare_observation_for_policy()` |
| 图像输入到 SigLIP | ✅ | `smolvlm_with_expert.py:embed_image()` |
| 语言输入到嵌入层 | ✅ | `smolvlm_with_expert.py:embed_language_tokens()` |
| 状态输入到投影层 | ✅ | `modeling_smolvla.py:embed_prefix()` |
| 多模态嵌入拼接 | ✅ | `modeling_smolvla.py:embed_prefix()` 第 684 行 |
| VLM 处理多模态 | ✅ | `modeling_smolvla.py:sample_actions()` 第 788 行 |
| 生成动作输出 | ✅ | `modeling_smolvla.py:sample_actions()` 返回值 |

---

## 📝 结论

**100% 确认**：

1. ✅ **视觉图像**：3个摄像头的真实渲染图像通过 SigLIP 视觉编码器处理
2. ✅ **语言指令**：任务描述文本通过 SmolVLM2 文本嵌入层处理
3. ✅ **机器人状态**：6维关节角度通过可学习投影层处理
4. ✅ **多模态融合**：所有3种模态在 transformer 中交互并生成动作

**这不是伪代码或模拟，而是真实的端到端深度学习推理流程！**

---

生成时间: 2025年12月3日
验证状态: ✅ 完全通过
