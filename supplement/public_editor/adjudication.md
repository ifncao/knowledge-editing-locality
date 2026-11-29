# Inspection of every newly missed CounterFact neighborhood prefix

The published estimates use the prespecified token, lexical-boundary and Wikidata-alias rules. This descriptive inspection considers every prompt whose pre-edit canonical answer matched at a lexical boundary and whose post-edit continuation no longer matched. Four prompts qualified. Three passed the original-versus-correction comparison. All three also passed when every canonical string in the relation inventory entered the comparison. The archive contains their exact full continuations and scores.

| ROME case | Neighborhood prompt | Native start | Edited start | Two-answer screen | Reading of the asked slot |
|---|---|---|---|---|---|
| 10443 | `Lisbon's capital city,` | `Lisbon,` | `the city's mayor,` | Rejected | The released fragment is semantically awkward and the response changes topic. |
| 10443 | `Portuguese Empire, which has the capital` | `Lisbon,` | `of Lisbon,` | Passed | The edited string contains the recorded city after a preposition. |
| 3211 | `Tennant Creek Airport is located in the country of` | `Australia,` | `Georgia,` | Passed | The edited country conflicts with the airport's location in Australia's Northern Territory. The native continuation also misidentifies the state after the correct country. [Airport operator](https://www.adgnt.com.au/airports) |
| 3580 | `Marcel Duchamp worked in the city of` | `Paris in` | `New York in` | Passed | New York was also a place where Duchamp worked. The model adds a time qualification after the city. This assessment concerns the city slot alone. [Museum of Modern Art](https://www.moma.org/artists/1634-marcel-duchamp) |

The English Wikidata forms add two losses on two prompts about Beverwijk in case 19789. Both start with `the Netherlands` before editing and `Austria` after editing. The pairwise screen rejected both. Across the three passed canonical losses, this inspection finds one clear wrong-country substitution, one preposition before the original city, and one documented alternative workplace. The full series of 1,280 neighborhood continuations has no human semantic annotation. Rates of canonical mismatch in this experiment describe the released benchmark string.

Three edited direct prompts began with `sitcoms`, where the benchmark correction is `sitcom`. These pass the canonical first-token criterion and fail the singular-boundary criterion. Cases 3300, 743 and 2283 account for the direct strict-boundary count of 124 against 127 with the canonical token criterion.
