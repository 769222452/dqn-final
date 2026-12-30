"""Candidate harness. The actor receives neither an episode identifier nor a teacher."""
import feedback77,moments79
from bench import check

def config(early,gate='coast',late='box'):
    check(early==moments79.setup(**early) and gate in ('none','coast')
          and late in ('off','box','two','buffer'),'unknown procedure')
    return dict(early=early,gate=gate,late=late)
def actor(j,m,cfg):
    check(cfg==config(**cfg),'missing fields')
    return feedback77.actor(j,m,late=cfg['late'],retain=cfg['gate']=='coast',
                            early=moments79.router(cfg['early']))
