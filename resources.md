# Recommender System Features

Temporal Dynamics / Dynamic r.s. (waht we actually want) - accounting for user drift, prompt user time to time
[Temporal Dynamics / Dynamic Recommender System](#user-taste-drift--temporal-dynamics-rs).

Combined one (new) Time-aware hybrid r.s. [here](#time-aware-hybrid-recommender-system)

Conversational where we implement an AI chatbot to do the following in [Conversational Recommender System](#conversational-recommender-system).

## Conversational Recommender System
-- a recommender system that engages users in a multi-turn dialogue — typically in natural language — to elicit user preferences, clarify needs, and generate personalized recommendations in real time.

aka CRS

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

aka DRS (dynamic r.s.)

- [A tourism destination recommender system using users’ sentiment and temporal dynamics](https://link.springer.com/article/10.1007/s10844-018-0496-5)
    - an actual implementation, uses preference and destination popularity drifting over time, end: ++ accuracy and quality > other r.s. under eval

- [Modeling Item-Specific Temporal Dynamics of Repeat Consumption for Recommender Systems](https://dl.acm.org/doi/abs/10.1145/3308558.3313594?casa_token=tBvTFjEMP8cAAAAA:QSU6iA8YhwAPfFLho-iPshlmS5weS85Ey3XRSdaGFtBUJ7NVjVyLA0fVnftPuDmcqn_HTBsk5eES)
    - deep dive into temporal dynamics, but it leans towards repeat consumption: chance of user repeating this action again? like buying the same thing online.
    - not good to use

businesses uses more subtle approach instead of direct prompt, like quizzes, feedback on sudden changes, etc.

## Hybrid Recommender System
basically just normal (?) r.s. but integrates multiple recommendation strategies—such as collaborative filtering, content-based filtering, knowledge-based, or demographic filtering—to produce more effective, personalized recommendations.

aka HRS

Example:
| Method                  | Recommendation                                                                       |
| ----------------------- | ------------------------------------------------------------------------------------ |
| Collaborative Filtering | Users like you enjoyed *Inception* and *Interstellar*.                               |
| Content-Based Filtering | You liked *Inception*, so we suggest *Tenet* (similar genre/director).               |
| Hybrid System           | Combines both — suggests *Tenet* (content-based) and *Interstellar* (collaborative). |

> what if we combine HRS (CF + CBF + ...) and DRS?

## Time-Aware Hybrid Recommender System
implementations of hybrid + dynamic recommender systems (i.e. systems that combine multiple methods and explicitly model temporal dynamics or evolving preferences)

kinda new, >=2021

| Name / Paper                                                                   | Domain                                    | Hybrid + Temporal Elements                                                                                                | Key Ideas / Architecture                                                                                                                                              |
| ------------------------------------------------------------------------------ | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| *Time-Aware Hybrid Recommendation Scheme* (Li & Han, 2021)                     | General recommendation                    | Combines content-based + collaborative filtering, but with time-awareness (i.e. recency / temporal decay)                 | They incorporate a time decay factor into the hybrid scoring, so that more recent interactions are weighted more heavily. ([SpringerLink][1])                         |
| *Time-Aware Hybrid Approach for Intelligent Recommendation Systems* (2021)     | Personal / group recs                     | Aggregates CF + content-based, while modeling changes in preferences over time                                            | They update user profiles over time and use temporal weighting when combining multiple recommendation techniques. ([Home][2])                                         |
| *Time-Aware CF & Temporal Association Rule–based Hybrid RS*                    | Service / personalized recommendation     | Uses collaborative filtering with temporal association rules to inject time sensitivity into the hybrid model             | They mine temporal association rules from user historical behavior and fuse with CF in a hybrid scheme. ([IGI Global][3])                                             |
| *Dynamic Weighted Hybrid Recommender Systems*                                  | Movies (MovieLens dataset)                | A hybrid CF + CBF system where the weights (blend factors) **dynamically change over time**                               | They estimate a confidence measure for each active item and adapt the blending weights accordingly to emphasize CF or CBF depending on data reliability. ([ICACT][4]) |
| *Hybrid Sequential Recommender via Time-aware Attentive Memory Network (MTAM)* | Sequential / session-based recommendation | This is more of a neural sequential hybrid, combining long-term and short-term interests with attention + temporal gating | It fuses hybrid signals (long- and short-term) in a time-aware architecture. ([arXiv][5])                                                                             |

[1]: https://link.springer.com/content/pdf/10.1007/s11704-020-0028-7.pdf?utm_source=chatgpt.com "FCS-20028-HL - Springer"
[2]: https://preview.hindawi.com/journals/complexity/2021/8826833/?utm_source=chatgpt.com "A Time-Aware Hybrid Approach for Intelligent Recommendation Systems for ..."
[3]: https://www.igi-global.com/article/time-aware-cf-and-temporal-association-rule-based-personalized-hybrid-recommender-system/276374?utm_source=chatgpt.com "Time-Aware CF and Temporal Association Rule-Based Personalized Hybrid ..."
[4]: https://icact.org/upload/2020/0192/20200192_finalpaper.pdf?utm_source=chatgpt.com "Dynamic Weighted Hybrid Recommender Systems - icact.org"
[5]: https://arxiv.org/pdf/2005.08598v1.pdf?utm_source=chatgpt.com "Hybrid Sequential Recommender via Time-aware Attentive Memory Network"


Watch out for:
- Scalability and computational cost — maintaining temporal models and dynamically adjusting weights can increase model complexity and inference cost.

- Latency / real-time updates — updating models or weights in real time may not always be feasible, especially for high-traffic systems.

- Data requirements — these models often require rich temporal logs and sufficient density of interactions to learn meaningful dynamics.

- Tuning and stability — dynamic blending introduces additional hyperparameters (how fast weights change, decay rates), which can make the system sensitive.

- Cold-start vs drift — while hybridization helps with cold-start, handling preference drift (i.e. users changing tastes over time) is subtle and must be distinguished from noise. User might just be browsing around clicking random and not their fav.

- Evaluation complexity — offline evaluation of dynamic systems is tricky (you need time-split experiments, simulate evolving behavior) and may not reflect real-world behavior changes.