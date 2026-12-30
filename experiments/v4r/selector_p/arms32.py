"""All arms keep the original six-level command and all reset between flights."""
GROUPS=('hard56','center32','outer32','debug4')
ARMS={'A':('original',0.),'B010':('always',.01),'P':('protect_opening',.01),
      'R':('short_reversal',.01),'T':('changed_lift',.01),'F':('end_check',.01)}
def enabled(tag,t,prev_cl,cl,prev_event,best):
    if tag not in ARMS:raise ValueError(tag)
    if tag=='A':return False
    if tag=='B010':return True
    if t<48.:return False
    if tag=='R':
        return (prev_event is not None and prev_event[2]==0. and 8<=t-prev_event[0]<=12 and prev_event[1]==best)
    if tag=='T':return prev_cl is not None and abs(cl-prev_cl)>1.e-10
    return True
