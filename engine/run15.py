"""The selected version, never a course parameter, controls the supervised head."""
import sys,os
if __name__=='__main__':os.environ['DEPLOY_VERSION']=sys.argv[2][1:]
from forecast import Forecast,ROOT,torch
v=int(os.environ['DEPLOY_VERSION'])
if v>=14:
    base=Forecast.__init__
    def init(self,b):
        base(self,b)
        w=torch.load(ROOT/f'adapt{v}.pt',map_location='cuda',weights_only=True)
        assert len(w)==2 and set(w)<=set(self.model.state_dict())
        self.model.load_state_dict(w,strict=False)
    Forecast.__init__=init
    if v>=15:from quick15 import install
    else:from quickfield import install
    install()
from fieldtest import main
if __name__=='__main__':main()
