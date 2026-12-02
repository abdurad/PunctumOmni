class Adapter:
 def __init__(self,path):
  import torch
  from transformers import AutoModelForImageTextToText,AutoProcessor
  from qwen_vl_utils import process_vision_info
  path=str(path)
  self.process=process_vision_info
  self.model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0').eval()
  self.processor=AutoProcessor.from_pretrained(path,padding_side='left',do_resize=False)
  self.diagnostics={}
 def inference(self,row):
  import torch
  messages=[dict(role='user',content=[dict(type='video',video=row['video_path'],min_pixels=64*32*32,total_pixels=14336*32*32,fps=2),dict(type='text',text=row['prompt'])])]
  text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  images,videos,kwargs=self.process(messages,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
  videos,metadata=zip(*videos);videos=list(videos);metadata=list(metadata)
  self.diagnostics={'video_metadata':metadata,'video_kwargs':kwargs,'sampled_frames':[int(v.shape[0]) for v in videos]}
  inputs=self.processor(text=[text],images=images,videos=videos,video_metadata=metadata,padding=True,return_tensors='pt',**kwargs).to('cuda:0')
  self.diagnostics['input_tokens']=int(inputs.input_ids.shape[-1])
  with torch.inference_mode():outputs=self.model.generate(**inputs,do_sample=False,max_new_tokens=512)
  trimmed=[out[len(ids):] for ids,out in zip(inputs.input_ids,outputs)]
  return self.processor.batch_decode(trimmed,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]


def main():
    from .baseline import main as evaluate
    evaluate('timelens')


if __name__ == '__main__':
    main()
