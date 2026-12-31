"""The studies of the article and the supplementary material as lists of settings.

Each setting is a dictionary with a data set, the number of a network, a method, a situation, and an attack. Situations:
  none        no attack
  assignment  honest devices, attacked assignment
  malicious   malicious devices, honest assignment
  combined    malicious devices, attacked assignment
  rogue       honest devices, attacked assignment, rogue gateway that holds most of the targeted class
Methods whose model does not depend on the assignment are only trained once for 'none' and 'assignment' and for 'malicious' and 'combined'."""
from itertools import product

from .attacks import ADAPTIVE, ESTABLISHED, KNOWN
from .config import DATASETS, DEVICE, FIVE, GATEWAY, HIERARCHICAL, SKETCH, STRONG, WITH_CLEAN_DATA, independent

NONE = [('none', None)]
MAIN, NEW = range(8), range(220, 228)                                  # numbers of the networks: main comparison, new networks
PARTS = list(product(('motor', 'activity', 'indoor'), range(30, 34)))  # 12 networks for parts and settings


def setting(dataset, network, method, situation='none', attack=None, **options):
    return dict(dataset=dataset, network=network, method=method, situation=situation, attack=attack, **options)


def under(method, attacks, attacked='combined'):
    """No attack and the given attacks. Methods that depend on the assignment are evaluated under the attacked one."""
    return NONE + [('malicious' if independent(method) else attacked, a) for a in attacks]


def main():
    """Tables S-III to S-VI, Fig. 3: main comparison in 40 networks"""
    for ds, s in product(DATASETS, MAIN):
        for m in GATEWAY + HIERARCHICAL:
            for sit, a in NONE + [('assignment', None), ('rogue', None)] + list(product(('malicious', 'combined'), ESTABLISHED)):
                yield setting(ds, s, m, sit, a)
            if m in HIERARCHICAL:                                      # the attacker also examines the opposite assignment
                for a in ESTABLISHED:
                    yield setting(ds, s, m, 'combined', a, attacker=dict(packed='malicious'))
        for m in ['RECOUNT'] + WITH_CLEAN_DATA + SKETCH + DEVICE:
            for sit, a in NONE + [('malicious', a) for a in ESTABLISHED] + ([] if m.startswith('device:') else [('rogue', None)]):
                yield setting(ds, s, m, sit, a)
        yield setting(ds, s, 'device:Server')                          # model of the clean examples alone


def one_average():
    """Table S-VII: gateway-level rules with one average per round"""
    for ds, s, m in product(DATASETS, MAIN, GATEWAY):
        for sit, a in NONE + list(product(('malicious', 'combined'), ESTABLISHED)):
            yield setting(ds, s, m, sit, a, training=dict(averages=1, steps=10))


def noise():
    """Table S-VIII: established attacks with noise of each device"""
    for ds, s, m, a in product(DATASETS, MAIN, ['RECOUNT'] + WITH_CLEAN_DATA + STRONG + ['device:NNM'], ('inner_product_noise', 'min_max_noise')):
        yield setting(ds, s, m, 'malicious', a)


def rare_classes():
    """Table S-IX: attack on a class of which at most four devices hold more than 40 examples (skipped in networks without such a class)"""
    for ds, s, m in product(DATASETS, MAIN, ['RECOUNT'] + WITH_CLEAN_DATA + STRONG + ['FedAvg', 'Median', 'RFA', 'NNM']):
        for sit, a in under(m, ('reversed', 'min_max', 'push')):
            yield setting(ds, s, m, sit, a, rare=True)


def new_networks():
    """Table S-X: 40 networks that did not influence any choice"""
    for ds, s, m in product(DATASETS, NEW, ['RECOUNT'] + WITH_CLEAN_DATA + STRONG):
        for sit, a in under(m, ESTABLISHED):
            yield setting(ds, s, m, sit, a)


ATTACKERS = {
    'links of 4 devices disturbed': dict(links=4), 'links of 8 devices disturbed': dict(links=8), 'links of 12 devices disturbed': dict(links=12),
    'links of 16 devices disturbed': dict(links=16), 'only malicious devices choose': dict(own=True), 'counts from neighbors': dict(knowledge='neighbors'),
    'main class known': dict(knowledge='main class'), 'rough counts': dict(knowledge='rough'),
    'links of 8, counts from neighbors': dict(links=8, knowledge='neighbors'), 'links of 8, main class known': dict(links=8, knowledge='main class'),
    'spreading only': dict(pack=False), 'packing only': dict(spread=False), 'complete control': {}}


def weaker_attackers():
    """Tables S-XI and S-XII, Fig. 4(a): attackers with less power or knowledge, colluding devices"""
    for ds, s, m, (name, a) in product(DATASETS, range(4), FIVE, ATTACKERS.items()):
        yield setting(ds, s, m, 'combined', 'min_max', attacker=a, label=name)


def few_malicious():
    """Table S-XI: 5 % and 10 % malicious devices"""
    for ds, s, m, share in product(DATASETS, range(4), FIVE, (.05, .1)):
        for sit in ('malicious', 'combined'):
            yield setting(ds, s, m, sit, 'min_max', share=share)


PROPERTIES = dict(reach=(2, 4, 5), alpha=(.05, .3, 1.), rho=(0., .6, .9), gateways=(6, 12))


def properties():
    """Table S-XI, Fig. 4(b): number of moved devices and properties of the network"""
    for ds, s in product(('motor', 'activity'), range(30, 34)):
        for m in FIVE:
            for moves in (0, 4, 8, 12, 16, 24):
                yield setting(ds, s, m, 'combined' if moves else 'malicious', 'min_max', attacker=dict(moves=moves))
            yield setting(ds, s, m, 'combined', 'min_max')
        yield setting(ds, s, 'RECOUNT', 'malicious', 'min_max')
        for key, values in PROPERTIES.items():
            for v in values:
                for m, sit in list(product(FIVE, ('malicious', 'combined'))) + [('RECOUNT', 'malicious')]:
                    yield setting(ds, s, m, sit, 'min_max', links={key: v})


def random_assignment():
    """Table S-XII: a new random assignment in each round"""
    for ds, s, m, a in product(DATASETS, range(4), GATEWAY, ESTABLISHED):
        yield setting(ds, s, m, 'malicious', a, random_assignments=True)


def silenced():
    """Table S-XII: the attacker silences the honest devices that hold most of the class"""
    for ds, s, m, n in product(DATASETS, range(4), ('RECOUNT', 'RECOUNT+', 'FedAvg'), (0, 2, 3, 8)):
        yield setting(ds, s, m, 'malicious', 'min_max', silenced=n)


def longer_training():
    """Table S-XIII: 60 and 120 rounds"""
    for ds, s, m, T in product(DATASETS, range(2), ['RECOUNT', 'RECOUNT+', 'device:FLTrust', 'sketch:FLAME', 'device:LASA', 'device:AlignIns'] + GATEWAY, (60, 120)):
        yield setting(ds, s, m, 'malicious' if independent(m) else 'combined', 'min_max', training=dict(rounds=T))


def balanced():
    """Table S-XIV: balanced class mixes"""
    for ds, s, alpha in product(('smartphone', 'gas'), range(30, 36), (1., 10., 1000.)):
        for m in ('RECOUNT', 'RECOUNT+', 'sketch:FLAME', 'device:LASA', 'device:AlignIns', 'FedAvg'):
            for sit, a in under(m, ('reversed', 'min_max', 'push')):
                yield setting(ds, s, m, sit, a, links=dict(alpha=alpha))
        for m, a in product(['RECOUNT', 'sketch:FLAME'] + WITH_CLEAN_DATA, ('push_changing_35', 'push_joint_8')):
            yield setting(ds, s, m, 'malicious', a, links=dict(alpha=alpha))


def measured():
    """Tables S-XV and S-XVI, Fig. 7(a) and (b): gateway reach measured in Antwerp and London"""
    for (city, K), ds, s in product((('antwerp', 100), ('london', 48)), ('motor', 'activity'), range(60, 67)):
        links = dict(city=city, devices=K)
        for m in ['RECOUNT', 'NormBound'] + WITH_CLEAN_DATA + STRONG + ['FedAvg', 'Median', 'RFA', 'NNM'] + HIERARCHICAL:
            for sit, a in NONE + [('malicious', 'min_max')] + ([] if independent(m) else [('combined', 'min_max')]):
                yield setting(ds, s, m, sit, a, links=links)
            if m in HIERARCHICAL:
                yield setting(ds, s, m, 'combined', 'min_max', links=links, attacker=dict(packed='malicious'))


def other_models():
    """Table S-XVII, Fig. 7(c) and (d): convolutional and large model"""
    networks = [('smartphone', s, dict(convolutional=True, rate=.2)) for s in range(40, 48)] + [(ds, s, dict(hidden=2048)) for ds, s in product(('motor', 'smartphone'), range(2))]
    for (ds, s, t), m in product(networks, ['RECOUNT', 'RECOUNT+', 'device:FLTrust', 'sketch:FLTrust'] + STRONG + ['FedAvg', 'Median', 'RFA', 'NNM']):
        for sit, a in NONE + [('malicious', 'min_max')] + ([] if independent(m) else [('combined', 'min_max')]):
            yield setting(ds, s, m, sit, a, training=t)


def share_of_malicious():
    """Table S-XVIII, Fig. 6(b) and (c): share of malicious devices"""
    methods = ['RECOUNT'] + WITH_CLEAN_DATA + ['NormBound', 'sketch:FLAME'] + ['device:' + r for r in ('AlignIns', 'FLAME', 'LASA', 'SignGuard', 'NNM', 'RFA', 'MultiKrum')] + ['RFA', 'FLAME']
    for ds, s, share, a, m in product(('motor', 'activity'), range(30, 35), (.1, .2, .3, .4, .45), ('reversed', 'min_max'), methods):
        yield setting(ds, s, m, 'malicious' if independent(m) else 'combined', a, share=share)
    for (ds, s), m in product(PARTS, ['RECOUNT'] + WITH_CLEAN_DATA + STRONG):       # 40 % of the devices send the common push
        yield setting(ds, s, m, 'malicious', 'push', share=.4)


def adaptive():
    """Table S-XIX, Fig. 6(a): attackers who adapt to the defense, new networks"""
    for ds, s, m, a in product(DATASETS, NEW, ['RECOUNT'] + WITH_CLEAN_DATA + STRONG, ADAPTIVE + KNOWN):
        yield setting(ds, s, m, 'malicious', a)


def guessed_update():
    """Section S-IV-B: choice of the two attacks that guess the update of the server, in the 16 networks in which the settings of RECOUNT were chosen"""
    for ds, s, m, c, varied in product(('motor', 'smartphone'), range(80, 88), WITH_CLEAN_DATA, (20, 35, 50, 70), ('', '_joint', '_changing')):
        yield setting(ds, s, m, 'malicious', f'guessed_{c}{varied}')


def earlier_form():
    """Section S-VII-E: RECOUNT in the new networks without the two parts that were added last, namely the adaptive limit and the square root in the votes"""
    for ds, s in product(DATASETS, NEW):
        for sit, a in under('RECOUNT', ESTABLISHED):
            yield setting(ds, s, 'RECOUNT', sit, a, judge=dict(adaptive_limit=False, vote_power=1.), label='earlier form')


def hidden_and_late():
    """Table S-XX: updates in the spread of the honest ones, late collusion"""
    methods = ['RECOUNT'] + WITH_CLEAN_DATA + STRONG + ['NormBound', 'device:CenteredClip', 'device:SignGuard', 'device:RFA', 'FLAME', 'RFA', 'NNM']
    for (ds, s), m, a in product(PARTS, methods, ('hidden_in_spread', 'min_max_from_10', 'min_max_from_20')):
        yield setting(ds, s, m, 'malicious' if independent(m) else 'combined', a)


def covering_gateway():
    """Table S-XXI: a gateway that covers malicious devices with the sketches of harmless updates"""
    for ds, s, m in product(DATASETS, MAIN, ('RECOUNT', 'RECOUNT+')):
        yield setting(ds, s, m, 'malicious', 'push')                   # without cooperation; the other two attacks are in the main comparison
        for a, request in product(('reversed', 'min_max', 'push'), (True, False)):
            yield setting(ds, s, m, 'combined', a, attacker=dict(packed='malicious'), covering=True, judge=dict(request=request))


def missing_class():
    """Table S-XXII: clean examples without the targeted class"""
    for (ds, s), m in product(PARTS, WITH_CLEAN_DATA):
        for sit, a in under(m, ('min_max', 'push')):
            yield setting(ds, s, m, sit, a, clean=dict(without_target=True))


def clean_data():
    """Table S-XXIII: number and origin of the clean examples"""
    for (ds, s), m, (n, shift) in product(PARTS, WITH_CLEAN_DATA, ((20, 0), (50, 0), (100, 0), (200, 0), (500, 0), (100, .25), (100, .5))):
        for sit, a in under(m, ('push', 'push_changing_35')):
            yield setting(ds, s, m, sit, a, clean=dict(number=n, shift=shift))


def number_of_votes():
    """Table S-XXIV: votes of n devices with nearly the same update"""
    for ds, s, (name, power) in product(DATASETS, range(30, 34), (('one vote', 1.), ('square root', .5), ('n votes', 0.))):
        for sit, a in under('RECOUNT', ('reversed', 'min_max', 'push', 'inner_product_noise')):
            yield setting(ds, s, 'RECOUNT', sit, a, judge=dict(vote_power=power), label=name)
        yield setting(ds, s, 'RECOUNT', 'malicious', 'min_max', share=.4, judge=dict(vote_power=power), label=name)


def sharing_limit():
    """Table S-XXV: limit of the approval for sharing"""
    for (ds, s), c in product(PARTS, (0., .2, .4, .6)):
        for sit, a in under('RECOUNT', ('reversed', 'min_max', 'push', 'push_changing_35', 'push_noise_35')):
            yield setting(ds, s, 'RECOUNT', sit, a, judge=dict(limit=c, adaptive_limit=c == .6), label=f'limit {c}')


PARTS_OF_RECOUNT = {
    'RECOUNT': {}, 'without judgment': dict(by='none', sharing=False), 'votes only': dict(sharing=False), 'uniqueness only': dict(by='none'),
    'votes counted without the uniqueness': dict(vote_power=0.), 'weights from one round': dict(accumulate=False), 'approval from one round': dict(decay=0.),
    'votes without limit': dict(full_vote_at=0.), 'constant tolerance': dict(spread_factor=0.)}
SETTINGS_OF_RECOUNT = {
    'random signs': dict(random_signs=True), 'sketch 16': dict(sketch=16), 'sketch 32': dict(sketch=32), 'sketch 64': dict(sketch=64), 'sketch 512': dict(sketch=512),
    'complete updates': dict(sketch=0), 'limit 0.5': dict(limit=.5), 'limit 0.7': dict(limit=.7), 'full vote at 0.1': dict(full_vote_at=.1),
    'full vote at 0.4': dict(full_vote_at=.4), 'step 0.5': dict(step=.5), 'step 0.7': dict(step=.7), 'tolerance 0.05': dict(tolerance=.05),
    'tolerance 0.2': dict(tolerance=.2), 'spread factor 1.5': dict(spread_factor=1.5), 'spread factor 3': dict(spread_factor=3.), 'decay 0.8': dict(decay=.8),
    'decay 0.95': dict(decay=.95), 'exponent 4': dict(power=4.), 'exponent 16': dict(power=16.), 'bound 1': dict(norm_bound=1.), 'bound 4': dict(norm_bound=4.)}
VARIANTS_WITH_CLEAN_DATA = {'RECOUNT+': {}, 'without the uniqueness': dict(sharing=False), 'limit 0.6': dict(limit=.6), 'bound 2': dict(norm_bound=2.)}


def variants():
    """Tables S-XXVI and S-XXVII, Fig. 5(c): parts and settings of RECOUNT"""
    for ds, s in PARTS:
        for name, o in {**PARTS_OF_RECOUNT, **SETTINGS_OF_RECOUNT}.items():
            for sit, a in under('RECOUNT', ('reversed', 'min_max', 'push')):
                yield setting(ds, s, 'RECOUNT', sit, a, judge=o, label=name)
            if name in PARTS_OF_RECOUNT:
                yield setting(ds, s, 'RECOUNT', 'malicious', 'min_max', share=.4, judge=o, label=name)
        for name, o in VARIANTS_WITH_CLEAN_DATA.items():
            for sit, a in under('RECOUNT+', ('reversed', 'push', 'push_changing_35', 'copied_device')):
                yield setting(ds, s, 'RECOUNT+', sit, a, judge=o, label=name)
        for name, check in (('with check of the sums', True), ('without check of the sums', False)):
            yield setting(ds, s, 'RECOUNT', 'rogue', judge=dict(check_sums=check), label=name)
        for name, o in (('bound 2', {}), ('without bound', dict(norm_bound=0.))):                  # reversed updates, enlarged 100 times
            yield setting(ds, s, 'RECOUNT', 'malicious', 'reversed', factor=100., judge=o, label='enlarged, ' + name)


def few_shared_examples():
    """Table S-XXVIII, upper part: 100 examples per device"""
    for ds, s, m in product(DATASETS, range(2), ['RECOUNT', 'RECOUNT+'] + STRONG + ['FedAvg', 'Median', 'RFA', 'NNM']):
        for sit, a in under(m, ('reversed', 'min_max')):
            yield setting(ds, s, m, sit, a, links=dict(examples=100))


def without_momentum():
    """Table S-XXVIII, lower part: no common momentum"""
    for ds, s, m in product(DATASETS, range(2), ['RECOUNT'] + STRONG + ['FedAvg', 'RFA', 'NNM']):
        for sit, a in under(m, ('reversed', 'min_max')):
            yield setting(ds, s, m, sit, a, training=dict(momentum=0.))


def participation():
    """Table S-XXXI: half of the devices take part in each round, 30 and 60 rounds"""
    for ds, s, m in product(DATASETS, range(2), ['RECOUNT', 'RECOUNT+', 'device:FLTrust'] + STRONG + ['FedAvg', 'Median', 'RFA', 'NNM']):
        for sit, a in under(m, ('reversed', 'min_max')):
            yield setting(ds, s, m, sit, a, training=dict(participation=.5))
    for ds, s, m, a in product(DATASETS, range(2), ('RECOUNT', 'RECOUNT+'), ('reversed', 'min_max')):
        yield setting(ds, s, m, 'malicious', a, training=dict(participation=.5, rounds=60))


def averages():
    """Section S-VII-C: averages per round in the gateways, without attack"""
    for ds, s, (n, steps) in product(DATASETS, MAIN, ((1, 10), (2, 5), (5, 2), (10, 1))):
        yield setting(ds, s, 'FedAvg', training=dict(averages=n, steps=steps))


def thresholds():
    """Section S-IV-C: thresholds of LASA and AlignIns in the 16 networks in which the settings of RECOUNT were chosen, best ones in the main comparison"""
    for ds, s, m, a, b in product(('motor', 'smartphone'), range(80, 88), ('LASA', 'AlignIns'), (1, 2, 3), (1, 2, 3)):
        for sit, k in under('device:', ESTABLISHED):
            yield setting(ds, s, f'device:{m}:{a}:{b}', sit, k)
    for ds, s, m in product(DATASETS, MAIN, ('device:AlignIns:2:1', 'device:LASA:1:1')):
        for sit, k in under(m, ESTABLISHED):
            yield setting(ds, s, m, sit, k)


STUDIES = {f.__name__: f for f in (
    main, one_average, noise, rare_classes, new_networks, weaker_attackers, few_malicious, properties, random_assignment, silenced, longer_training, balanced,
    measured, other_models, share_of_malicious, adaptive, guessed_update, earlier_form, hidden_and_late, covering_gateway, missing_class, clean_data, number_of_votes, sharing_limit, variants,
    few_shared_examples, without_momentum, participation, averages, thresholds)}
