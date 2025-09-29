# Recommender System Features


## Conversational Recommender System
a bit outdated, like 2016 - 2019
- [Towards Conversational Recommender Systems](https://dl.acm.org/doi/abs/10.1145/2939672.2939746?casa_token=NUqzgUtLwsUAAAAA:OezgSraTvl9PsXIQedLmgzZykd2cjPw3piqu1FJs2sVMeMFR7tERmxs43XVgWVtmF6bu8Vb7wBmo)
    - the base of c.r.s. here, shows base stats of this >25% better than static r.s.

- [Conversational Recommender System](https://dl.acm.org/doi/abs/10.1145/3209978.3210002?casa_token=mz7ua5g6AKUAAAAA:Z6HWyK_tOESsp_SNBq7Rhr3Gtp21L4162Z21PMvJ7mB2ZlDCDij7V82RIa0-UXGYAGy8ZE78EtxK)
    - also base of c.r.s., built agentic model (deep learning) 

- [A Survey on Conversational Recommender Systems](https://dl.acm.org/doi/abs/10.1145/3453154?casa_token=5wkjXnYombwAAAAA:Zi9d9ZJyiyfqs_5VEZJ-TzJOrwe23l7Gmd_LFYZ1aH_1-1uP3eeMEuo48I8U-YhXR1BCQoNBK3pd)
    - talks about all r.s. approaches / solutions they found, eval on them, and gaps


## User Taste Drift \\ Temporal Dynamics R.S.
user taste drift: over time, user taste (what they feel like watching) can deviate from old taste, but r.s. still giving old taste
prompting every now and then aims to solve this, does it work tho?

- [A tourism destination recommender system using users’ sentiment and temporal dynamics](https://link.springer.com/article/10.1007/s10844-018-0496-5)
    - an actual implementation, uses preference and destination popularity drifting over time, end: ++ accuracy and quality > other r.s. under eval

- [Modeling Item-Specific Temporal Dynamics of Repeat Consumption for Recommender Systems](https://dl.acm.org/doi/abs/10.1145/3308558.3313594?casa_token=tBvTFjEMP8cAAAAA:QSU6iA8YhwAPfFLho-iPshlmS5weS85Ey3XRSdaGFtBUJ7NVjVyLA0fVnftPuDmcqn_HTBsk5eES)
    - deep dive into temporal dynamics, but it leans towards repeat consumption: chance of user repeating this action again? like buying the same thing online.
    - not good to use

businesses uses more subtle approach instead of direct prompt, like quizzes, feedback on sudden changes, etc.

