"""Additive public relation encoder, no teacher, learner or executor capability."""
from ..stage8c4n.structure import features


def counts(observation, context, view):
    if observation.tick!=context.tick:raise ValueError('stale public observation')
    if any(p.generation>context.tick for p in observation.packets):raise ValueError('future packet')
    current={c.packet_id for c in context.candidates}
    pp={p.packet_id:p for p in observation.packets}
    if len(pp)!=len(observation.packets):raise ValueError('duplicate public packet identity')
    if set(view.actions[:-1])!=current or view.actions[-1]!='idle':raise ValueError('candidate/view mismatch')
    return [sum(p.flow_id==pp[a].flow_id and p.packet_id not in current and
                not p.feedback_pending and not p.acknowledged for p in observation.packets)
            if a!='idle' else 0 for a in view.actions]


def encode(model, observation, context, view, variant='B4', *, relation=True):
    extra=counts(observation,context,view)
    rows,mask=features(model,observation,context,view,variant)
    # Width-matched original-information control: same 28 columns, last zero.
    return [row+[count/16 if relation else 0.] for row,count in zip(rows,extra)],mask
