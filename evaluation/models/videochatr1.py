import sys
from .native import EXTERNAL

class Predictor:
 def __init__(self,path):
  import torch
  from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
  native=EXTERNAL/'VideoChat-R1/Videochat-R1/src_eval';sys.path.insert(0,str(native))
  from my_qwen_utils import process_vision_info
  self.process=process_vision_info
  self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(path),torch_dtype=torch.bfloat16,use_sliding_window=True,attn_implementation='sdpa',device_map='cuda:0').eval()
  self.processor=AutoProcessor.from_pretrained(str(path))
 def inference(self,row):
  import torch
  messages=[dict(role='user',content=[dict(type='text',text=row['prompt']),dict(video=row['video_path'],total_pixels=3584*28*28,min_pixels=16*28*28)])]
  text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  images,videos,kw=self.process(messages,return_video_kwargs=True,client=None)
  inputs=self.processor(text=[text],images=images,videos=videos,fps=kw['fps'],padding=True,return_tensors='pt').to('cuda:0')
  with torch.inference_mode():outputs=self.model.generate(**inputs,max_new_tokens=2048,use_cache=True)
  return self.processor.batch_decode([outputs[0][len(inputs.input_ids[0]):]],skip_special_tokens=True,clean_up_tokenization_spaces=True)[0]

def main():
    from .baseline import main as evaluate
    evaluate('videochatr1')


if __name__ == '__main__':
    main()
