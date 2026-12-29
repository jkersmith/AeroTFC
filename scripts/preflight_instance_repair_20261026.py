def modules(system):return dict(prefix=system.analysis.prefix,base_analysis=system.analysis.base,detail_analysis=system.analysis.detail,
    base_bridge=system.base_bridge,detail_bridge=system.detail_bridge,receiver_tail=system.receiver.tail,
    receiver_head=system.receiver.head,quality=system.receiver.qualities,entropy=system.entropy_model,selector=system.selector)

def optimizer_groups(system):
    return [dict(params=list(module.parameters()),lr=1e-5 if name in ['prefix','receiver_tail','receiver_head'] else 1e-4,
        base_lr=1e-5 if name in ['prefix','receiver_tail','receiver_head'] else 1e-4,name=name) for name,module in modules(system).items()]
