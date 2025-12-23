import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, AutoConfig

class MiniLLaVAModel(nn.Module):
    def __init__(self, vision_model_path, llm_model_path):
        super().__init__()
        print("Loading Mini-LLaVA...")

        siglip_full = AutoModel.from_pretrained(vision_model_path, torch_dtype=torch.float16)
        self.vision_tower = siglip_full.vision_model
        self.vision_tower.requires_grad_(False)

        del siglip_full

        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_path, torch_dtype=torch.float16)
        self.llm.requires_grad_(False)

        self.vision_hidden_size = self.vision_tower.config.hidden_size
        self.text_hidden_size = self.llm.config.hidden_size

        self.projector = nn.Sequential(
            nn.Linear(self.vision_hidden_size, self.text_hidden_size),
            nn.GELU(),
            nn.Linear(self.text_hidden_size, self.text_hidden_size),
        )
        self.projector.requires_grad_(True)

    def forward(self, pixel_values, input_ids, attention_mask=None, labels=None):
        """
        pixel_values: (B, 3, H, W) (image)
        input_ids: (B, S) (text)
        """
        with torch.no_grad():
            vision_outputs = self.vision_tower(pixel_values)
            image_features = vision_outputs.last_hidden_state  # (B, N, D_v)
        
        image_embeddings = self.projector(image_features) # (B, N, D_t)

        text_embeddings = self.llm.model.embed_tokens(input_ids) # (B, S, D_t)

        inputs_embeds = torch.cat([image_embeddings, text_embeddings], dim=1)  # (B, N+S, D_t)

        if attention_mask is not None:
            batch_size, num_patches = image_embeddings.shape[0], image_embeddings.shape[1]

            image_mask = torch.ones(
                (batch_size, num_patches),
                dtype=attention_mask.dtype,
                device=attention_mask.device
            )

            attention_mask = torch.cat([image_mask, attention_mask], dim=1)  # (B, N+S)

        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels
        )

        return outputs

