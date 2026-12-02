import os, sys, json, ast
from pathlib import Path
HERE=Path(__file__).resolve().parent
VENDOR=HERE.parents[1]/'external/Chronus'
sys.path.insert(0,str(VENDOR))
for key,value in dict(LOWRES_RESIZE='384x32',HIGHRES_BASE='0x32',VIDEO_RESIZE='0x64',VIDEO_MAXRES='448',VIDEO_MINRES='288',MAXRES='1536',MINRES='0',FORCE_NO_DOWNSAMPLE='1',LOAD_VISION_EARLY='1',PAD2STRIDE='1').items(): os.environ[key]=value
class Predictor:
    def __init__(self,path):
        path=Path(path)
        import torch
        # Old timm scripted activations crash with this ROCm container; use eager math.
        torch.jit._state.disable()
        from chronus.model.builder import load_pretrained_model
        from chronus.model.language_model.chronus_qwen import ChronusConfigQwen
        # Resolve author-relative encoder filenames without modifying checkpoint files.
        cfg=ChronusConfigQwen.from_pretrained(str(path))
        cfg.speech_encoder=str(path/'large-v3.pt')
        cfg.music_encoder=str(path/'BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt')
        original_load=torch.load
        def author_load(*args,**kwargs):
            if args and Path(str(args[0])).name in ('large-v3.pt','BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt'):
                kwargs.setdefault('weights_only',False)
            return original_load(*args,**kwargs)
        torch.load=author_load
        try:
            self.tokenizer,self.model,self.processor,_=load_pretrained_model(str(path),None,config=cfg,attn_implementation='sdpa')
        finally:
            torch.load=original_load
        encoder=self.model.get_model().speech_encoder
        if encoder.whisper_model is None or encoder.beats_model is None:
            raise RuntimeError('Author loader did not load both audio encoders')
        self.model=self.model.eval().bfloat16()
        self.torch=torch
        import numpy as np, librosa, whisper
        tree=ast.parse((VENDOR/'inference/eval.py').read_text())
        func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_audio')
        space=dict(torch=torch,np=np,librosa=librosa,whisper=whisper)
        exec(compile(ast.Module(body=[func],type_ignores=[]),'author_load_audio','exec'),space)
        self.load_audio=space['load_audio']
        self.last_diagnostics={}
    def inference(self,item):
        import numpy as np, subprocess, tempfile
        from PIL import Image
        from decord import VideoReader,cpu
        from chronus.conversation import conv_templates,SeparatorStyle
        from chronus.datasets.preprocess import tokenizer_speech_image_token
        from chronus.mm_utils import KeywordsStoppingCriteria,process_anyres_video
        from chronus.constants import DEFAULT_SPEECH_TOKEN,DEFAULT_IMAGE_TOKEN,IMAGE_TOKEN_INDEX
        torch=self.torch
        vr=VideoReader(item['video_path'],ctx=cpu(0),num_threads=1)
        indices=np.linspace(0,len(vr)-1,min(len(vr),64),dtype=int).tolist()
        duration=len(vr)/vr.get_avg_fps()
        # Preserve author eval.py: full-video frames, at most 20 native 30-second audio chunks.
        interval=duration/max(len(indices)-1,1)
        stamps=[torch.tensor(self.tokenizer('second{%.1f}'%(interval*i))['input_ids']).cuda() for i in range(len(indices))]
        self.processor.do_resize=False;self.processor.do_center_crop=False
        frames=[process_anyres_video(Image.fromarray(frame),self.processor).unsqueeze(0) for frame in vr.get_batch(indices).asnumpy()]
        video=torch.cat(frames).bfloat16().cuda()
        with tempfile.TemporaryDirectory(prefix='punctum-chronus-') as temp:
            wav=str(Path(temp)/'audio.wav')
            subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',item['video_path'],'-vn','-ac','1','-ar','16000',wav],check=True)
            mel,length,chunks,speech=self.load_audio(wav)
        conv=conv_templates['qwen_1_5'].copy()
        conv.append_message(conv.roles[0],DEFAULT_SPEECH_TOKEN+DEFAULT_IMAGE_TOKEN+'\n'+item['prompt'])
        conv.append_message(conv.roles[1],None)
        ids=tokenizer_speech_image_token(conv.get_prompt(),self.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).cuda()
        stop=conv.sep if conv.sep_style!=SeparatorStyle.TWO else conv.sep2
        self.last_diagnostics=dict(sampled_frames=len(indices),source_duration=duration,audio_chunks=int(chunks[0]),input_tokens=int(ids.shape[1]),audio=True,audio_policy='author_eval_first_20_30s_chunks',audio_seconds_available=min(duration,600.0),audio_truncated_by_author_policy=duration>600)
        with torch.inference_mode():
            output=self.model.generate(inputs=ids,images=[video],images_highres=[video],modalities='video',speech=[mel.bfloat16().cuda()],speech_lengths=[length.cuda()],speech_chunks=[chunks.cuda()],speech_wav=[speech.bfloat16().cuda()],attention_mask=ids.ne(151643).long(),use_cache=True,stopping_criteria=[KeywordsStoppingCriteria([stop],self.tokenizer,ids)],do_sample=False,num_beams=1,max_new_tokens=1024,temperature=0,top_p=None,timestamp=[stamps],time_interval=[interval])
        return self.tokenizer.batch_decode(output,skip_special_tokens=True)[0].strip()


def main():
    from .baseline import main as evaluate
    evaluate('chronus')


if __name__ == '__main__':
    main()
