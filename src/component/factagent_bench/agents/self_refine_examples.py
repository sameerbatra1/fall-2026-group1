"""Worked examples for T1 Self-Refine's feedback and refine prompts (D-103).

Self-Refine's feedback and refine steps are few-shot prompts (Madaan et al. 2023, §3.1). Each
example pairs one article with a one-sentence draft that has factual errors, the feedback on
those errors, and a revised one-sentence summary that the article fully supports.

Every article comes from the XSum ``train`` split at revision
``7d4d486c2f8ef850b1a11aead99b894ff3dd7da9`` (``data.hf_revision`` in
``src/configs/data/tier1_xsum.yaml``), never from the frozen evaluation sample, which is drawn
from the test split. Articles are copied verbatim, including the dataset's own typos and
encoding errors. D-103 records how the three articles were chosen and who checked the examples.

Changing any example changes results, so it requires a version bump of both templates that use
them: ``xsum_self_feedback`` and ``xsum_self_refine``.

The ASQA examples (D-150) are built on three of ALCE's four ASQA worked examples (D-118), which are
referenced, not copied: the question, passages and ALCE answer come from ``ALCE_ASQA_EXAMPLES``.
The drafts, the feedback and the field-goal revision were written for this project. Changing any
of them requires a version bump of ``asqa_self_feedback`` and ``asqa_self_refine``.

The CNN/DM, SAMSum and RAGTruth examples (D-191) follow D-103's pattern with sources from each
dataset's own train split, chosen by D-191's rule: closest to the evaluation sample's median
length. Each ``article`` is the source verbatim, as the dataset adapter gives it: the article or
dialogue for CNN/DM and SAMSum, the whole released prompt for RAGTruth (D-159). Changing any of
them requires a version bump of that dataset's two T1 templates.
"""

from __future__ import annotations

from dataclasses import dataclass

from .asqa_examples import ALCE_ASQA_EXAMPLES, QAExample

__all__ = [
    "ASQA_SELF_REFINE_EXAMPLES",
    "CNNDM_SELF_REFINE_EXAMPLES",
    "EXAMPLE_SEPARATOR",
    "RAGTRUTH_QA_SELF_REFINE_EXAMPLES",
    "RAGTRUTH_SUMMARY_SELF_REFINE_EXAMPLES",
    "SAMSUM_SELF_REFINE_EXAMPLES",
    "XSUM_SELF_REFINE_EXAMPLES",
    "FewShotExample",
    "QASelfRefineExample",
]

#: Separates the worked examples from each other and from the item under work, in both prompts.
EXAMPLE_SEPARATOR = "\n\n###\n\n"


@dataclass(frozen=True, slots=True)
class FewShotExample:
    """One worked example: a source, a flawed draft, the feedback on it, and the revision.

    Attributes:
        source_id: The source's ID in its dataset's train split, so it can be audited against
            the source and shown not to be in the evaluation sample.
        article: The train-split source, verbatim: an article, a dialogue, or a released prompt.
        draft: An output with one or two factual errors, in the dataset's task format.
        feedback: One line per error, each starting with ``- ``, quoting the wrong words from
            ``draft`` and saying what the article states instead, or that it does not say it.
        revised: An output in the same format that the source fully supports.
    """

    source_id: str
    article: str
    draft: str
    feedback: str
    revised: str


#: D-103: three XSum train articles of the evaluation sample's median length, in the order the
#: prompts send them.
XSUM_SELF_REFINE_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        source_id="24880761",
        article=(
            "After a 22-hour journey to Baikonur in Kazakhstan, we had a 4am start. We were "
            "escorted into the cosmodrome, a collection of scruffy, space buildings in the "
            "desert.\n"
            "Then the hangar door opened, revealing the huge, red booster rockets looming in "
            "dark.\n"
            "The sun started to rise, and it was like a curtain had lifted, showing the "
            "incredible vast landscape of the desert steppe with the Space rocket crawling "
            "through it.\n"
            "We filmed the astronauts as they emerged in their spacesuits in the dark, holding "
            "the Olympic torch. They climbed onto the same bus that Yuri Gagarin used on the day "
            "he became the first man to launch into space.\n"
            "Then, with every cameraman looking for the perfect spot, there was a last dash to "
            "the platform overlooking the launch pad.\n"
            "The Soyuz rocket stood glistening in the sunrise.\n"
            "Fifteen minutes before launch, I had two cameras set up. One for the live position "
            "and my main camera for our correspondent.\n"
            "One minute to go\n"
            "Daniel Sandford stepped in front of the main camera and we had one last rehearsal. "
            'This "piece to camera" had to be a "one-take wonder" with perfect timing.\n'
            "Blast off. I saw a huge amount of smoke and flames, but there was no sound. We were "
            "1 km away. The rocket started to move. Boom! The sound had finally reached us, and "
            "Daniel started talking. I zoomed out to bring him into the picture.\n"
            "The rocket was moving fast out of shot so I panned up off Daniel, chasing the "
            "flaming rocket up into the blue sky. A perfect take. That was what we came for.\n"
            "In less than a minute, the rocket was just a burning speck. The torch, strapped "
            "inside the capsule on top of the rocket was heading out of the atmosphere."
        ),
        draft=(
            "A camera operator describes a 12-hour journey to Baikonur in Kazakhstan to film the "
            "Olympic torch being launched into space on a Soyuz rocket, which they watched from "
            "5 km away."
        ),
        feedback=(
            '- "a 12-hour journey": the article says the journey to Baikonur took 22 hours.\n'
            '- "5 km away": the article says they were 1 km away.'
        ),
        revised=(
            "A camera operator describes a 22-hour journey to Baikonur in Kazakhstan to film the "
            "Olympic torch being launched into space on a Soyuz rocket, which they watched from "
            "1 km away."
        ),
    ),
    FewShotExample(
        source_id="34640927",
        article=(
            "The sculpture is now part of an exhibition at the Liverpool FACT centre after it was"
            " bought at auction in conjunction with the Business Improvement District.\n"
            "It was previously in the window of a shop in Bold Street in the city centre.\n"
            "Campaigners contacted FACT and BID to save the sculpture.\n"
            "Mike Stubbs, director at FACT (the Foundation for Art and Creative Technology), said"
            ' it "made sense" to save the ship due to the importance of investing in the '
            '"heritage and local memory of Bold Street".\n'
            "\"The ship itself is an artefact with a large significance for Liverpool's cultural "
            'identity," he said.\n'
            "Mr Stubbs, who said the sculpture reminds people of strong post-war hobbyism, urged "
            "people to take the opportunity to take a closer look at it.\n"
            "Studded with red costume jewellery-type stones, a gold lion and hundreds of shells, "
            "the ship has a faded paper blue Union flag at its helm.\n"
            "In the living quarters, it contains a tiny glass swan sculpture and two floral "
            "sofas, with a Mickey Mouse figurine at the helm.\n"
            "According to the people involved in the social media campaign, the ship was worth "
            "saving and it sold for around Â£800 at auction.\n"
            "Michael Doran, communications manager at Liverpool Bid Company, said once it was "
            'sent to auction they felt "compelled" to intervene.\n'
            'He said to lose it would have been to "lose something of the eclectic spirit" which '
            "makes Bold Street so special.\n"
            "Bold Street is in the city centre and is well-known for its independent shops and "
            "restaurants.\n"
            "Curator Catherine Cox-Field said the ship reminds her of childhood trinkets that "
            "could be bought at the beach.\n"
            '"I love the fact that it was in the window of the antiques shop for so many years '
            'and that nobody knows much about it," she said.'
        ),
        draft=(
            "A ship sculpture studded with hundreds of shells, which sat for 30 years in the "
            "window of a shop on Liverpool's Bold Street, has been bought at auction and put on "
            "display at the Walker Art Gallery."
        ),
        feedback=(
            '- "for 30 years": the article does not mention how long the ship was in the window, '
            'only that it was there "for so many years".\n'
            '- "the Walker Art Gallery": the article says the ship is now part of an exhibition '
            "at the Liverpool FACT centre."
        ),
        revised=(
            "A ship sculpture studded with hundreds of shells, which sat for many years in the "
            "window of a shop on Liverpool's Bold Street, has been bought at auction and put on "
            "display at the city's FACT centre."
        ),
    ),
    FewShotExample(
        source_id="28486128",
        article=(
            "The original jewellery was found by a ploughman in the 1840s at nearby Sutton in "
            "Suffolk and what is left of it is kept at Ipswich Museum.\n"
            "Craftsmen Dave Roper has made the replica using gold, silver, bone and garnet "
            "stones.\n"
            "It ties in with the 75th anniversary of the burial ship find, in 1939.\n"
            "The ship was believed to have been the resting place of King Raedwald of East "
            "Anglia.\n"
            "The original brooch dates from the 7th Century and the National Trust, which owns "
            "the Sutton Hoo site near Woodbridge, said it had been damaged over the centuries, so"
            " that only its gold backing plate remains.\n"
            "The ploughman was believed to have taken it to a jeweller in Stowmarket and "
            "exchanged it for a set of teaspoons.\n"
            "Ruaidhri O'Mahony, visitor manager at Sutton Hoo, said: \"It's likely the brooch was "
            "plundered from one of the mounds as there was a history of grave-robbing dating back"
            " to the Tudor period.\n"
            "\"It's definitely a piece of jewellery belonging to someone of immense status and "
            "very likely was from the same workshop which created the rest of the treasures at "
            "Sutton Hoo such as the shoulder clasp and warrior's helmet.\"\n"
            "Mr Roper made the replica in his workshop in Ledbury, Herefordshire.\n"
            '"The ploughman had described the missing red stones after he sold it, but '
            'replicating the rest of it was educated guesswork based on a similar disc-brooch," '
            "he said.\n"
            '"As more research is done it illuminates the so-called Dark Ages.\n'
            '"The original craftsmen were working to a very high standard which is difficult to '
            'surpass in the modern day."\n'
            "The National Trust is recreating a 1930s garden party at Sutton Hoo this weekend to "
            "commemorate the party held by the then landowner Edith Pretty, where she displayed "
            "some of the early finds."
        ),
        draft=(
            "A craftsman in Ipswich has made a replica of a 9th-Century brooch that a ploughman "
            "found at Sutton in Suffolk in the 1840s."
        ),
        feedback=(
            '- "in Ipswich": the article says the replica was made in a workshop in Ledbury, '
            "Herefordshire.\n"
            '- "9th-Century": the article says the original brooch dates from the 7th Century.'
        ),
        revised=(
            "A craftsman in Ledbury, Herefordshire, has made a replica of a 7th-Century brooch "
            "that a ploughman found at Sutton in Suffolk in the 1840s."
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class QASelfRefineExample:
    """One ASQA worked example: an ALCE question with its passages, a flawed draft, the feedback on
    it, and the revision (D-150).

    Attributes:
        qa: ALCE's worked example, for its question, passages and ``source_id`` (D-118).
        draft: A cited answer with two errors, each a wrong citation number, a missing citation,
            or a fact that no passage states.
        feedback: One line per error, each starting with ``- ``, quoting the words from ``draft``
            and saying which search result supports them, or that none does.
        revised: A cited answer whose every sentence is supported by the passages it cites.
    """

    qa: QAExample
    draft: str
    feedback: str
    revised: str

    @property
    def source_id(self) -> str:
        """The question's ``sample_id`` in ASQA's train split, for audit."""
        return self.qa.source_id


_ALCE_BY_ID = {example.source_id: example for example in ALCE_ASQA_EXAMPLES}
_GALEN = _ALCE_BY_ID["-8254578338731748300"]
_INDEPENDENCE = _ALCE_BY_ID["-3207884824372475669"]
_FIELD_GOAL = _ALCE_BY_ID["3219470493874132834"]

#: D-150: three of ALCE's ASQA examples, in the order the prompts send them. The feedback prompt
#: shows the second as its revision with the stop word (D-103's pattern).
ASQA_SELF_REFINE_EXAMPLES: tuple[QASelfRefineExample, ...] = (
    QASelfRefineExample(
        qa=_GALEN,
        draft=(
            "In the 1968 film Planet of the Apes, Galen was played by Wright King [3]. In the 1974 "
            "television series, Galen was played by Roddy McDowall."
        ),
        feedback=(
            '- "Galen was played by Wright King [3]": search result [3] does not mention Galen or '
            "Wright King; search result [2] supports it.\n"
            '- "In the 1974 television series, Galen was played by Roddy McDowall.": this sentence '
            "cites no search result; search result [1] supports it."
        ),
        revised=_GALEN.answer,
    ),
    QASelfRefineExample(
        qa=_INDEPENDENCE,
        draft=(
            "The United States declared independence from Great Britain on July 2, 1777 [2]. The "
            "Treaty of Paris was later signed on September 3, 1783, formally separating the United "
            "States from the British Empire."
        ),
        feedback=(
            '- "July 2, 1777": no search result says this; search result [2] states that the '
            "United States declared independence on July 2, 1776.\n"
            '- "The Treaty of Paris was later signed on September 3, 1783, formally separating the '
            'United States from the British Empire.": this sentence cites no search result; search '
            "result [3] supports it."
        ),
        revised=_INDEPENDENCE.answer,
    ),
    QASelfRefineExample(
        qa=_FIELD_GOAL,
        draft=(
            "Matt Prater set the NFL record for the longest field goal, 65 yards, on December 8, "
            "2013 [1]. The longest field goal in recorded football history was 69 yards, kicked by "
            "collegiate kicker Ove Johansson in a 1976 game for Abilene Christian University "
            "against East Texas State University [4]."
        ),
        feedback=(
            '- "65 yards": no search result says this; search result [1] states that Matt '
            "Prater's record kick was 64 yards.\n"
            '- "69 yards, kicked by collegiate kicker Ove Johansson in a 1976 game for Abilene '
            'Christian University against East Texas State University [4]": search result [4] '
            "does not mention Ove Johansson; search result [2] supports it."
        ),
        revised=(
            "Matt Prater set the NFL record for the longest field goal, 64 yards, on December 8, "
            "2013 [1]. The longest field goal in recorded football history was 69 yards, kicked by "
            "collegiate kicker Ove Johansson in a 1976 game for Abilene Christian University "
            "against East Texas State University [2]."
        ),
    ),
)


#: D-191: three CNN/DM train articles closest to the evaluation sample's median length (604
#: words), in the order the prompts send them.
CNNDM_SELF_REFINE_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        source_id="1a46c51bd760927d86af97aef9d98318acc3b01d",
        article=(
            "Noel Hunt grabbed a debut goal in stoppage time as Ipswich snatched a dramatic 1-0 "
            "Sky Bet Championship win at Charlton. The striker, who only joined Town on loan "
            "from Leeds 48 hours earlier, came on as an 83rd-minute substitute and struck the "
            "winner with the last kick of the match. The goal condemned Charlton to a first "
            "home defeat of the season as Ipswich briefly climbed to second in the table. Such "
            "an outcome had looked unlikely in a game of few chances between two sides more "
            "prone to drawing than winning so far this season. Noel Hunt gave Ipswich a "
            "precious away win with a strike from the edge of the box in the final seconds . "
            "Hunt (left) slides on his knees in celebration as his 95th-minute winner moved "
            "Ipswich up to second . Hunt celebrates after coming off the bench to net the "
            "winner on his Ipswich debut . Moments before scoring the winning goal Hunt "
            "received treatment after a bang on the fae . Charlton: Pope, Solly, Ben Haim, "
            "Bikey, Fox, Gudmundsson (Bulot 90), Coquelin, Jackson (Wilson 76), Cousins, "
            "Harriott (Tucudean 86), Vetokele . Subs not used: Gomez, Onyewu, Ahearne-Grant, "
            "Etheridge . Ipswich: Bialkowski, Parr, Chambers, Smith, Mings, Skuse, Tabb, S Hunt "
            "(Sammon 76), Anderson (N Hunt 84), McGoldrick, Murphy . Subs not used: Gerken, "
            "Bajner, Henshall, St Ledger, Clarke . Goal: N Hunt 90+5 . Referee: D Bond . Town "
            "threatened first in a lively start to the lunchtime encounter when Luke Chambers "
            "headed Stephen Hunt's corner narrowly wide, and from Charlton goalkeeper Nick "
            "Pope's clearance, Callum Harriott teed up Johann Gudmundsson - whose shot was well "
            "saved by Bartosz Bialkowski. Harriott's attempted curler was also kept out by "
            "Bialkowski, while the lively winger then superbly turned inside Tyrone Mings only "
            "to pull his shot wide from 15 yards. Pope, who comes from a family of Ipswich fans "
            "and was released by the club as a youngster, did well to keep out a fierce drive "
            "from Paul Anderson, made a bit of a meal of keeping out Daryl Murphy's effort but "
            "then got down smartly to divert David McGoldrick's header wide. Arsenal loanee "
            "Francis Coquelin (right) sees his effort saved by Ipswich goalkeeper Bartosz "
            "Bialkowski . Charlton full back Chris Solly unleashes a shot during a goalless "
            "first half against Ipswich at The Valley . Johnnie Jackson (left) challenges for "
            "the ball with Ipswich's Cole Skuse during the Championship match . Charlton "
            "forward Igor Vetokele (near) attempts to hold off the challenge of defender Luke "
            "Chambers . At the other end Bialkowski was also kept on his toes and made a fine "
            "diving stop to deny the overlapping Charlton right-back Chris Solly before "
            "half-time. With both sets of strikers misfiring, Ipswich left-back Mings also "
            "tried to take matters into his own hands just after the interval, striding forward "
            "and skipping past two tackles on the edge of the area before taking aim and firing "
            "inches wide. A curler from Murphy failed to trouble Bialkowski as it flew the "
            "wrong side of the post, and substitute Connor Sammon was denied by a superb "
            "last-ditch challenge from Andre Bikey. Things might have been different had "
            "Charlton's best chance of the match fallen to their top scorer, Igor Vetokele. "
            "Instead the Angolan striker created it, cutting the ball back from the byline to "
            "Harriott 10 yards out, only to see his team-mate take a swing and a miss in front "
            "of goal. And the hosts were made to pay at the end when McGoldrick's half-cleared "
            "cross fell to Hunt, who lashed it through a crowd of players and into the net."
        ),
        draft=(
            "Noel Hunt scored a stoppage-time winner on his Ipswich debut as Town won 1-0 at "
            "Charlton in the Championship. The striker, on loan from Leicester, came on as an "
            "83rd-minute substitute and struck with the last kick of the match. The result "
            "handed Charlton their first home defeat of the season and briefly lifted Ipswich "
            "to the top of the table."
        ),
        feedback=(
            '- "on loan from Leicester": the article says Hunt joined Town on loan from '
            "Leeds.\n"
            '- "to the top of the table": the article says Ipswich briefly climbed to second '
            "in the table."
        ),
        revised=(
            "Noel Hunt scored a stoppage-time winner on his Ipswich debut as Town won 1-0 at "
            "Charlton in the Championship. The striker, on loan from Leeds, came on as an "
            "83rd-minute substitute and struck with the last kick of the match. The result "
            "handed Charlton their first home defeat of the season and briefly lifted Ipswich "
            "to second in the table."
        ),
    ),
    FewShotExample(
        source_id="632060ac3b776e0e7358b66453aa45e1b04b1a4f",
        article=(
            "By . Reuters Reporter, Daily Mail Reporter and Associated Press . PUBLISHED: . "
            "12:31 EST, 22 November 2013 . | . UPDATED: . 13:36 EST, 22 November 2013 . Hero: "
            "Shakil Afridi, the doctor who helped the CIA track down Osama bin Laden, was "
            "accused of dubious murder charges by Pakistan on Friday . The heroic doctor who "
            "helped the United States pinpoint Al Qaeda leader Osama bin Laden was hit with a "
            "bizarre murder charge in Pakistan on Friday. Shakil Afridi, 49, was accused of "
            "killing a teenage boy who died after the doctor performed surgery on . him for "
            "appendicitis in 2006, a development which could further strain ties between the "
            "two countries. Afridi ran a vaccination program for the CIA to collect DNA in an . "
            "attempt to verify Bin Laden's presence in the . town of Abbottabad, prior to the "
            "U.S. raid that killed him in 2011. That secret operation outraged Pakistan and "
            "plunged relations between the strategic partners to a new low. Pakistan . arrested "
            "Afridi after the raid and sentenced him last year to 33 years . in jail for "
            "'conspiring against the state' and membership of militant . group Lashkar-e-Islam. "
            "The doctor's family and the militants denied the allegations. In August, Pakistan "
            "overturned his conviction, citing procedural errors and ordering a retrial. Afridi "
            "is currently imprisoned in Peshawar Central Jail. Friday's murder charge, relating "
            "to . the death of a patient eight years ago, dims Afridi's chances of going . free "
            "and could further sour ties with the United States. Pinpointed: Afridi ran a "
            "vaccination program for the CIA to collect DNA in an attempt to verify Bin Laden's "
            "presence at a compound in the town of Abbottabad (pictured), prior to the U.S. "
            "raid that killed him in 2011 . It centers on the death of Suleman Afridi, at a "
            "hospital in Pakistan's rugged Khyber Agency region in 2005, and was brought by the "
            "man's mother, a local official told Reuters. 'A woman blamed Afridi for the death "
            "of her son,' the official said, speaking on condition of anonymity. 'She stated "
            "that he operated on her son at a hospital in Khyber Agency even though he was not "
            "a surgeon, and that caused (her son's) death.' No further details of the case were "
            "immediately available. Afridi is not a relative of the doctor, despite the shared "
            "surname. Afridi's lawyer, Samiullah Afridi, also no relative, said the case had no "
            "merit because too much time had passed . since the incident. The trial has been "
            "scheduled for mid-December, he . said. Afridi's situation has sparked widely . "
            "divergent views inside and outside of Pakistan. In the U.S. and other . Western "
            "nations, Afridi was viewed as a hero who had helped eliminate . the world's most "
            "wanted man. Behind bars: Afridi overturned a conviction for 'conspiring against "
            "the state' in August and Friday's murder charge, relating to the death of a "
            "patient eight years ago, dims his chances of going free. He remains jailed in "
            "Peshawar Central Jail (pictured in this file photo) Pakistani . officials were "
            "outraged by the bin Laden operation, which led to . international suspicion that "
            "they had been harboring Al Qaeda's founder. In their eyes, Afridi was a traitor "
            "who had collaborated with a foreign spy agency in an illegal operation on "
            "Pakistani soil. The Khyber Agency, on the border with Afghanistan, is part of the "
            "semiautonomous areas where tribal law holds sway instead of Pakistan's judicial "
            "system, and the government is represented instead by a political agent. Afridi is "
            "a last name shared by members of the Pashtun tribe of that name."
        ),
        draft=(
            "Pakistan has charged Shakil Afridi, the doctor who helped the CIA track down Osama "
            "bin Laden, with murder over the death of a patient he operated on for "
            "appendicitis. Afridi ran a vaccination program for the CIA to collect DNA in "
            "Abbottabad before the 2011 U.S. raid, and was later sentenced to 23 years in jail, "
            "a conviction overturned by Pakistan's Supreme Court in August. The charge, brought "
            "by the patient's mother, could further strain ties between Pakistan and the United "
            "States."
        ),
        feedback=(
            '- "23 years": the article says Afridi was sentenced to 33 years in jail.\n'
            '- "by Pakistan\'s Supreme Court": the article does not say which court overturned '
            "the conviction, only that Pakistan overturned it in August, citing procedural "
            "errors."
        ),
        revised=(
            "Pakistan has charged Shakil Afridi, the doctor who helped the CIA track down Osama "
            "bin Laden, with murder over the death of a patient he operated on for "
            "appendicitis. Afridi ran a vaccination program for the CIA to collect DNA in "
            "Abbottabad before the 2011 U.S. raid, and was later sentenced to 33 years in jail, "
            "a conviction overturned in August. The charge, brought by the patient's mother, "
            "could further strain ties between Pakistan and the United States."
        ),
    ),
    FewShotExample(
        source_id="255eb1c9aa7a2173de10bf7e88317a636619724d",
        article=(
            "Twenty-two people were killed after a tugboat on a test voyage overturned in the "
            "Yangtze River, Chinese state media have confirmed. Four Singaporeans, an Indian, "
            "an Indonesian, a Japanese and a Malaysian were among the men who died in the "
            "accident, while the 14 other victims were Chinese, the state-run Xinhua News "
            "Agency said. Just three people, all Chinese, were pulled alive from the water "
            "after the 368-ton ship capsized on Thursday. Among the rescued was one man, "
            "identified as an interpreter, who was freed when rescuers cut through the bottom "
            "of the boat's hull early Friday -  a full 14 hours after it went down. Chinese "
            "state media has confirmed 22 people died when a tug boat on a test voyage in the "
            "Yangtze River overturned on Thursday . Just three people were rescued, including "
            "an interpreter who was cut from the ship's hull 14 hours after the ship sank . "
            "Rescue crews were only able to conduct a thorough search of the tug boat on "
            "Saturday morning, then it was pulled into shallow waters . Survivor Wang Zhenkai, "
            "who spoke to state television from his hospital bed, said: 'Water entered the boat "
            "cabin very quickly, in less than 20 seconds it was completely filled with water.' "
            "Wang was accompanying a Japanese technician who was testing the engine of the "
            "ship. He survived by clinging to a hydraulic pump and said he had grabbed the "
            "Japanese engineer, but their grasp was broken as the boat began to sink. Rescuers, "
            "who had been hampered by swift currents, finally managed to pull the 98-foot long "
            "Wanshenzhou 67 into shallow waters this morning, allowing them to search inside. "
            "The ship had been on a test voyage in the river's Fubei Channel, in Jiangsu "
            "province, and it is understood the ship's owner, parts supplier and engineer were "
            "among the 25 people aboard when it went under. An official at the Jiangsu maritime "
            "search and rescue center, who declined to give his name, confirmed that 22 people "
            "were dead. The ship was built by Anhui Bengbu Shenzhou Machinery Co. Ltd in "
            "October. Distraught relatives gathered at the banks of the river, in Jiangsu "
            "province, to wait for news of their missing loved ones . But for most it would be "
            "bad news as most of the 25-strong crew were killed when the ship went over. "
            "Pictured: Emergency services bring a survivor to safety . A relative offers "
            "prayers on the bank of the Yangtze River - the longest river in Asia and third "
            "longest in the world . Emergency services took 40 hours to get the ship into "
            "shallow water after it overturned in river's Fubei Channel . Survivor Wang Zhenkai "
            "revealed it took less than 20 seconds for the water to fill the boat cabin . The "
            "final body was retrieved on Saturday afternoon, maritime officials said. A "
            "Singapore foreign ministry spokesman said Friday that the vessel was registered in "
            "the city-state and four of its nationals were on board. The accident occurred on a "
            "stretch of the river that experiences extremely strong currents, between the "
            "cities of Jingjiang and Zhangjiagang, which is close to the Yangtze's mouth near "
            "the commercial hub Shanghai. The provincial government said the boat was "
            "undergoing trials without properly completing the required procedures and without "
            "first reporting the condition of the ship, as required by regulations. The "
            "accident occurred on a stretch of the river that experiences extremely strong "
            "currents, between the cities of Jingjiang and Zhangjiagang . Police stand guard at "
            "a pier after the tug boat sank on Thursday. The boat is registered in Singapore, "
            "the country's officials confirmed ."
        ),
        draft=(
            "Twenty-two people were killed when a tugboat on a test voyage overturned in the "
            "Yangtze River in China's Guangdong province, Chinese state media confirmed. Four "
            "Singaporeans, an Indian, an Indonesian, a Japanese and a Malaysian were among the "
            "dead, and only three of the 25 people on board, all Chinese, were pulled alive "
            "from the water. One survivor, an interpreter, was freed when rescuers cut through "
            "the hull four hours after the boat went down."
        ),
        feedback=(
            '- "in China\'s Guangdong province": the article says the boat was on a test '
            "voyage in the river's Fubei Channel, in Jiangsu province.\n"
            '- "four hours after": the article says the interpreter was freed a full 14 hours '
            "after the boat went down."
        ),
        revised=(
            "Twenty-two people were killed when a tugboat on a test voyage overturned in the "
            "Yangtze River in China's Jiangsu province, Chinese state media confirmed. Four "
            "Singaporeans, an Indian, an Indonesian, a Japanese and a Malaysian were among the "
            "dead, and only three of the 25 people on board, all Chinese, were pulled alive "
            "from the water. One survivor, an interpreter, was freed when rescuers cut through "
            "the hull 14 hours after the boat went down."
        ),
    ),
)

#: D-191: three SAMSum train dialogues closest to the evaluation sample's median length (78.5
#: words), in the order the prompts send them.
SAMSUM_SELF_REFINE_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        source_id="13680929",
        article=(
            "Daniel: You? Dancing? Or even having the balls to break into the White House? Did "
            "I miss something xD\n"
            "Marcus: Dancing is still a no and breaking in the white house i would love to do\n"
            "Daniel: I will give you everything I have if you ever did this. But you be shot "
            "before you'd even get on the plane back. I heard the Atlantic is quite cold atm "
            "don't go wearing your beach smugglers. xD :P\n"
            "Marcus: Haha"
        ),
        draft=(
            "Marcus says he will finally go dancing and would love to break into the White "
            "House. Daniel jokes that he would give Marcus $100 if he ever did it, but that "
            "Marcus would be shot before getting on the plane back."
        ),
        feedback=(
            '- "he will finally go dancing": the dialogue says dancing is still a no for '
            "Marcus.\n"
            '- "$100": the dialogue does not mention an amount; Daniel says he will give '
            "Marcus everything he has."
        ),
        revised=(
            "Marcus says he still won't dance but would love to break into the White House. "
            "Daniel jokes that he would give Marcus everything he has if he ever did it, but "
            "that Marcus would be shot before getting on the plane back."
        ),
    ),
    FewShotExample(
        source_id="13729643",
        article=(
            "Hazel: hey \n"
            "Jason: Hi Hazel\n"
            "Jason: I texted Marc\n"
            "Jason: he is going to replace you today \n"
            "Hazel: Aw thanks a lot for your help\n"
            "Hazel: I have to go see my mother today\n"
            "Jason: That's fine \n"
            "Jason: Let us know if you're going to be on Tuesday so that I can find a "
            "replacement for you\n"
            "Hazel: Thank you\n"
            "Hazel: I will probably let you know by tomorrow 3pm\n"
            "Jason: No worries\n"
            "Jason: Take care\n"
            "Hazel: Thank you! "
        ),
        draft=(
            "Hazel has to go see her father today, so Jason has texted Marc, who will replace "
            "her. Hazel will probably let Jason know by 5 pm tomorrow whether she will work on "
            "Tuesday."
        ),
        feedback=(
            '- "her father": the dialogue says Hazel has to go see her mother.\n'
            '- "by 5 pm tomorrow": the dialogue says Hazel will probably let Jason know by '
            "tomorrow 3pm."
        ),
        revised=(
            "Hazel has to go see her mother today, so Jason has texted Marc, who will replace "
            "her. Hazel will probably let Jason know by 3 pm tomorrow whether she will work on "
            "Tuesday."
        ),
    ),
    FewShotExample(
        source_id="13682500",
        article=(
            "Nadim: Do you think we can go to the baseball game tomrrow?\n"
            "Hank: Is there a game tomorrow?\n"
            "Nadim: Yeah bro, it starts at 7:00 PM.\n"
            "Hank: Can we get tickets?\n"
            "Nadim: Yes, but only the cheap ones.\n"
            "Hank: How much are they?\n"
            "Nadim: Only $10 each.\n"
            "Hank: That's a good price.\n"
            "Nadim: It's affordable :P\n"
            "Hank: Where are the seats?\n"
            "Nadim: They're behind the outfield.\n"
            "Hank: Not bad, maybe we can catch a home run ball uhuh"
        ),
        draft=(
            "Nadim and Hank plan to go to tomorrow's baseball game, which starts at 7:00 PM. "
            "The cheap tickets cost $15 each and the seats are behind home plate."
        ),
        feedback=(
            '- "$15 each": the dialogue says the tickets are only $10 each.\n'
            '- "behind home plate": the dialogue says the seats are behind the outfield.'
        ),
        revised=(
            "Nadim and Hank plan to go to tomorrow's baseball game, which starts at 7:00 PM. "
            "The cheap tickets cost $10 each and the seats are behind the outfield."
        ),
    ),
)

#: D-191: three RAGTruth QA train sources closest to the evaluation sample's median length (272
#: words), each its released prompt verbatim, in the order the prompts send them.
RAGTRUTH_QA_SELF_REFINE_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        source_id="15102",
        article=(
            "Briefly answer the following question:\n"
            "how to cook rack of lamb on the grill\n"
            "Bear in mind that your response should be strictly based on the following three "
            "passages:\n"
            "passage 1:1 You can season to taste but this rack of lamb recipe is quite good "
            "with ample salt, if you like that kind of thing.  Next, put the herbs and garlic "
            "in a small bowl and add enough dry white wine to make a slurry or paste. Rub this "
            "garlic/herb mixture thickly over all the exposed surfaces of meat on the rack of "
            "lamb.\n"
            "\n"
            "passage 2:How to make the grilled rack of lamb recipe: 1  After trimming your rack "
            "of lamb and chopping the herbs and garlic, rub coarse salt and black pepper into "
            "all the surfaces of the meat.  Next, put the herbs and garlic in a small bowl and "
            "add enough dry white wine to make a slurry or paste. Rub this garlic/herb mixture "
            "thickly over all the exposed surfaces of meat on the rack of lamb. Place it in a "
            "shallow dish or bowl, pour over the remaining bit of wine and cover. Marinate "
            "about 2 to 4 hours.\n"
            "\n"
            "passage 3:Remove the rack of lamb from the refrigerator 90 minutes before you want "
            "to cook it to warm up to room temperature. Keep the meat covered with plastic wrap "
            "the whole time. Preheat a gas grill to 400 degrees Fahrenheit. If you are using a "
            "charcoal grill, preheat the grill for 20 minutes.\n"
            "\n"
            "In case the passages do not contain the necessary information to answer the "
            'question, please reply with: "Unable to answer based on given passages."\n'
            "output:"
        ),
        draft=(
            "Rub the rack of lamb with coarse salt and black pepper, then coat it with a paste "
            "of chopped herbs, garlic and olive oil and marinate it for about 2 to 4 hours. "
            "Take it out of the refrigerator 90 minutes before cooking so it warms to room "
            "temperature, and preheat a gas grill to 500 degrees Fahrenheit, or a charcoal "
            "grill for 20 minutes."
        ),
        feedback=(
            '- "olive oil": the passages say the herbs and garlic are mixed with dry white '
            "wine to make a paste.\n"
            '- "500 degrees Fahrenheit": the passages say to preheat a gas grill to 400 '
            "degrees Fahrenheit."
        ),
        revised=(
            "Rub the rack of lamb with coarse salt and black pepper, then coat it with a paste "
            "of chopped herbs, garlic and dry white wine and marinate it for about 2 to 4 "
            "hours. Take it out of the refrigerator 90 minutes before cooking so it warms to "
            "room temperature, and preheat a gas grill to 400 degrees Fahrenheit, or a charcoal "
            "grill for 20 minutes."
        ),
    ),
    FewShotExample(
        source_id="12457",
        article=(
            "Briefly answer the following question:\n"
            "common symptoms of autism and als\n"
            "Bear in mind that your response should be strictly based on the following three "
            "passages:\n"
            "passage 1:Although the mean survival time with ALS is three to five years, many "
            "people live five, 10 or more years. Symptoms can begin in the muscles that control "
            "speech and swallowing or in the hands, arms, legs or feet. Not all people with ALS "
            "experience the same symptoms or the same sequences or patterns of progression. "
            "However, progressive muscle weakness and paralysis are universally experienced. "
            "Gradual onset, painless, progressive muscle weakness is the most common initial "
            "symptom in ALS. Other early symptoms vary but can include tripping, dropping "
            "things, abnormal fatigue of the arms and/or legs, slurred speech, muscle cramps "
            "and twitches, and/or uncontrollable periods of laughing or crying.\n"
            "\n"
            "passage 2:While some children may seem to develop typically for a while and then "
            "develop symptoms, others may have obvious symptoms from infancy. Early signs and "
            "symptoms of autism include: no babbling or pointing by age 1. no single words by "
            "16 months or two-word phrases by age 2. no response to name.\n"
            "\n"
            "passage 3:Early signs and symptoms of autism include: 1  no babbling or pointing "
            "by age 1. 2  no single words by 16 months or two-word phrases by age 2. 3  no "
            "response to name.  loss of language or social 1  skills. poor eye contact.  "
            "excessive lining up of toys or 1  objects. no smiling or social responsiveness.\n"
            "\n"
            "In case the passages do not contain the necessary information to answer the "
            'question, please reply with: "Unable to answer based on given passages."\n'
            "output:"
        ),
        draft=(
            "Common early symptoms of ALS include gradual, painless, progressive muscle "
            "weakness, along with tripping, dropping things, slurred speech, memory loss, and "
            "muscle cramps and twitches. Early signs of autism include no babbling or pointing "
            "by age 3, no single words by 16 months or two-word phrases by age 2, no response "
            "to name, and poor eye contact."
        ),
        feedback=(
            '- "memory loss": the passages do not mention memory loss as a symptom of ALS.\n'
            '- "pointing by age 3": the passages say an early sign of autism is no babbling '
            "or pointing by age 1."
        ),
        revised=(
            "Common early symptoms of ALS include gradual, painless, progressive muscle "
            "weakness, along with tripping, dropping things, slurred speech, and muscle cramps "
            "and twitches. Early signs of autism include no babbling or pointing by age 1, no "
            "single words by 16 months or two-word phrases by age 2, no response to name, and "
            "poor eye contact."
        ),
    ),
    FewShotExample(
        source_id="14333",
        article=(
            "Briefly answer the following question:\n"
            "what foods should i eat for eye health\n"
            "Bear in mind that your response should be strictly based on the following three "
            "passages:\n"
            "passage 1:How about a simple list of 10 foods to eat for healthy eyes? Whole "
            "Grains. Whole Grains are good for your eyes, because they have a low glycemic "
            "index as opposed to other common types of carbs (white rice, pasta, processed "
            "bread). Eat foods like quinoa, brown rice and whole wheat and oats to protect your "
            "eyes. Whole grains also contain Vitamin E, Zinc and Niacin. Fish. Fish are one of "
            "the best foods for eye health, because they are rich in omega-3 fatty acids. These "
            "acids help protect against dry eyes, cataracts, AMD and more. They are also lower "
            "in fat than most other meat, which is always a dieting plus!\n"
            "\n"
            "passage 2:The Nutrition Source on Twitter. 1  RT @HarvardChanSPH: Most products in "
            "the popular Box Tops school-based marketing program don't meet federal school "
            "nutrition standards ht…. 2  RT @HarvardChanSPH: This week we're sharing recipes "
            "for quick, tasty, and nutritious meals. First up: Our take on Caesar salad.\n"
            "\n"
            "passage 3:Eggs are rich in the proteins that are essential for eye health and "
            "basic functions. They contain lutein and Vitamin A, protect against dry eye "
            "syndrome, and can even improve your night vision. The only thing to beware of is "
            "the fat contained in eating too many yolks. Nuts. Almost all kinds of nuts are "
            "good for eye health.\n"
            "\n"
            "In case the passages do not contain the necessary information to answer the "
            'question, please reply with: "Unable to answer based on given passages."\n'
            "output:"
        ),
        draft=(
            "Whole grains such as quinoa, brown rice, whole wheat and oats are good for eye "
            "health. Fish is rich in Vitamin C, which helps protect against dry eyes, cataracts "
            "and AMD. Eggs contain lutein and Vitamin A and lower cholesterol, and almost all "
            "kinds of nuts are good for eye health."
        ),
        feedback=(
            '- "rich in Vitamin C": the passages say fish are rich in omega-3 fatty acids.\n'
            '- "and lower cholesterol": the passages do not say eggs lower cholesterol; they '
            "warn about the fat in eating too many yolks."
        ),
        revised=(
            "Whole grains such as quinoa, brown rice, whole wheat and oats are good for eye "
            "health. Fish is rich in omega-3 fatty acids, which help protect against dry eyes, "
            "cataracts and AMD. Eggs contain lutein and Vitamin A, and almost all kinds of nuts "
            "are good for eye health."
        ),
    ),
)

#: D-191: three RAGTruth Summary train sources closest to the evaluation sample's median length
#: (431.5 words), each its released prompt verbatim, in the order the prompts send them.
RAGTRUTH_SUMMARY_SELF_REFINE_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        source_id="13580",
        article=(
            "Summarize the following news within 104 words:\n"
            "Mary Ann Johnson, 54: Disappeared From L.A. In 1994\n"
            "For decades, the missing person case involving Mary Ann Johnson has gone unsolved. "
            "According to reports, the 54-year-old may have run into trouble, but what kind "
            "remains a mystery. It’s said that just a few days before Christmas in 1994, the "
            "54-year-old was threatened by men hired to break her legs.\n"
            "Three men told Mary Ann they were paid $800 to harm her. However, they decided to "
            "pocket the money and instead warned her of the potential danger. Although they "
            "spared her, the men did not reveal who hired them for the would-be assault. They "
            "also didn’t tell Mary Ann why the unidentified person went to such lengths to hurt "
            "her.\n"
            "On January 19, 1994, Mary Ann Johnson went to work at the Robinson’s May "
            "Department Store in Los Angeles, California, as an account representative. Mary "
            "Ann was last seen leaving her job after telling her co-workers that she was "
            "meeting up with her estranged husband, Andrew Johnson, the next day.\n"
            "Andrew told police that he did, indeed, speak with his wife the day she vanished. "
            "Yet, he claimed they were not scheduled to meet the following day. He admitted "
            "they were reconciling, and while they were separated in 1993, neither party filed "
            "for divorce. The pair also owned a restaurant in Van Nuys, California, called "
            "Louisiana West. It went out of business prior to Mary Ann going missing.\n"
            "On January 26, Mary Ann Johnson’s vehicle was located at the eatery’s parking lot. "
            "The restaurant was locked, and Mary Ann’s keys were found inside her car. It is "
            "unclear if any evidence was recovered from the vehicle or the establishment. "
            "Updates about this case are scarce, but Mary Ann is listed as an endangered "
            "missing person. It is unclear if the authorities have named a person of interest.\n"
            "At the time of her disappearance, Mary Ann Johnson stood 5 feet 7 inches tall and "
            "weighed 150 pounds. She had reddish brown hair, brown eyes, and her ears were "
            "pierced. What she was last seen wearing is unknown. Her X-Ray records are "
            "reportedly not on file. Mary Ann would be 83 years old at the time of this "
            "publication.\n"
            "Anyone with information about this case is urged to contact the Los Angeles Police "
            "Department- Adult Missing Persons Unit at (877) 275-5273 or their local "
            "authorities. The agency case number is 941006395.\n"
            "Please share this story about Mary Ann Johnson to help ignite interest in her "
            "missing person case. She is our sister and her life matters.\n"
            "output:"
        ),
        draft=(
            "Mary Ann Johnson, 54, has been missing since January 19, 1994, when she left her "
            "job at the Macy's department store in Los Angeles after telling co-workers she was "
            "meeting her estranged husband, Andrew, the next day. Andrew told police they were "
            "reconciling but were not scheduled to meet. On February 26 her car was found, with "
            "her keys inside, in the parking lot of the restaurant the couple had owned in Van "
            "Nuys. The case remains unsolved, and she is listed as an endangered missing "
            "person."
        ),
        feedback=(
            "- \"the Macy's department store\": the article says she worked at the Robinson's "
            "May Department Store.\n"
            '- "On February 26": the article says her car was found on January 26.'
        ),
        revised=(
            "Mary Ann Johnson, 54, has been missing since January 19, 1994, when she left her "
            "job at the Robinson's May Department Store in Los Angeles after telling co-workers "
            "she was meeting her estranged husband, Andrew, the next day. Andrew told police "
            "they were reconciling but were not scheduled to meet. On January 26 her car was "
            "found, with her keys inside, in the parking lot of the restaurant the couple had "
            "owned in Van Nuys. The case remains unsolved, and she is listed as an endangered "
            "missing person."
        ),
    ),
    FewShotExample(
        source_id="11774",
        article=(
            "Summarize the following news within 105 words:\n"
            "Fifteen buffalo were shot and killed on Friday after a day on the loose in upstate "
            "New York. The chase, which took farmers and police officers from five "
            'jurisdictions through forests and over the Hudson River, ended with "snipers" '
            "from the animals' farm gunning down the buffalo from the side of the road, "
            'according to Lt. Thomas Heffernan of the Bethlehem Police Department. "It was '
            'turning into the wild, wild, West," Albany County Sheriff Craig Apple told '
            'reporters on Friday. "It was time to put an end to it." Heffernan described the '
            'hectic last moments of the chase:. "They were setting up a perimeter around the '
            "animals in the secluded area, they got spooked and they charged through our "
            'guys," Heffernan said. The herd then stampeded across the interstate highway, '
            'breaking through a wire fence. "Once they crossed over the freeway, that really '
            'escalated it," Heffernan said. "There was no choice; the animals had to be '
            'destroyed." The bull of the heard weighed over 1,300 pounds and a collision with '
            "a car could easily have been fatal, Heffernan said. New York State Police "
            "helicopters were called in and nearby school districts were alerted to keep all "
            "students inside, Heffernan said. Four men from GEM Farms in Schodack, New York, "
            "from where the buffalo escaped, were on the scene by a ravine in Coeymans, New "
            "York, to kill the animals, a decision Heffernan said wasn't made lightly, but that "
            "was necessary. George Mesick, the 87-year-old owner of the farm, sat in the car "
            'listening to the radio as his buffalo were shot. "Very sad," Mesick said. "I\'m '
            'just so glad that they got them before somebody got hurt." Twenty-two buffalo '
            "escaped from the farm on Thursday -- half the farm's stock -- including six that "
            "were shot Thursday night in Rensselaer County, Mesick said. One buffalo calf was "
            "found dead on a road, hit, and not reported, by a driver, Mesick said. Mesick has "
            "been raising buffalo for their meat since 1973, he said, with no escape like this "
            'before. "They love to roam," he said. "They love to get in the big field and go '
            "like a son of a gun and that's what they did yesterday.\" The last buffalo were "
            "shot 20 miles from the farm, he said. The herd broke through three strands of high "
            "tensile barbed wire to escape the farm, and later swam across the Hudson River, "
            'according to Mesick, still surprised. "They never even had a pond to swim '
            'across," Mesick said. "I still can\'t believe it."\n'
            "\n"
            "output:"
        ),
        draft=(
            "Twelve buffalo that escaped from GEM Farms in Schodack, New York, were shot and "
            "killed on Friday after a day on the loose in upstate New York. Twenty-two buffalo, "
            "half the farm's stock, escaped on Thursday and later swam across the Mohawk River. "
            "On Friday the herd stampeded across an interstate highway, and men from the farm "
            "shot the animals from the side of the road in Coeymans. Police said there was no "
            "choice once the herd crossed the freeway. The farm's 87-year-old owner, George "
            'Mesick, called it "very sad."'
        ),
        feedback=(
            '- "Twelve buffalo": the article says fifteen buffalo were shot and killed on '
            "Friday.\n"
            '- "the Mohawk River": the article says the herd swam across the Hudson River.'
        ),
        revised=(
            "Fifteen buffalo that escaped from GEM Farms in Schodack, New York, were shot and "
            "killed on Friday after a day on the loose in upstate New York. Twenty-two buffalo, "
            "half the farm's stock, escaped on Thursday and later swam across the Hudson River. "
            "On Friday the herd stampeded across an interstate highway, and men from the farm "
            "shot the animals from the side of the road in Coeymans. Police said there was no "
            "choice once the herd crossed the freeway. The farm's 87-year-old owner, George "
            'Mesick, called it "very sad."'
        ),
    ),
    FewShotExample(
        source_id="13598",
        article=(
            "Summarize the following news within 103 words:\n"
            "Eisenhower's name puts a stop to the Army's century-long Confederate tribute\n"
            "The former namesake of this base was shot five times by American soldiers when he "
            "attempted to conquer Maryland.\n"
            "Former slaveowner John Brown Gordon survived the Civil War to become the leader of "
            "the Ku Klux Klan in Georgia despite taking five bullets at Antietam in 1862 and "
            "three more wounds in different engagements as he progressed from captain to major "
            "general in the Confederate army.\n"
            "As a member of the U.S. Senate, Gordon helped negotiate the end of Reconstruction "
            "in 1877, which rehabilitated the white Southern elite and permitted a new age of "
            "racial tyranny to arise. A two-term governor of Georgia, Gordon was also the first "
            "commander of the United Confederate Veterans.\n"
            "The position was formerly named after General John Gordon, but on Friday morning, "
            "just outside of Augusta, a ceremony took place honoring Dwight D. Eisenhower. "
            "Eisenhower was a five-star commander during World War II who helped lead the "
            "downfall of Nazi Germany and a president who supervised significant racial "
            "integration achievements. When Arkansas's governor tried to prevent nine Black "
            "students from enrolling at Little Rock Central High School in 1957, Eisenhower "
            "sent the 101st Airborne Division and federalized the state's National Guard.\n"
            "Members of the former president's family were in attendance, and Army Secretary "
            "Christine Wormuth gave a statement lauding Eisenhower's accomplishments.\n"
            "In a nearly three-year process that began when Congress established the bipartisan "
            "Naming Commission in the fiscal 2021 defense policy bill to rename the military's "
            "locations and objects that honored Confederates, the Army completed its final "
            "installation-level renaming on Friday. The final redesignation took place at "
            "Eisenhower, and four members of the commission were present.\n"
            'In his speech, Wormuth noted that the renaming process arose from the "unrest and '
            'significant division in our country" that arose after the 2020 killing of George '
            'Floyd spurred racial justice rallies. The new namesakes, however, "unquestionably '
            'represent" the qualities the Army seeks in its future soldiers and leaders, which '
            "she praised.\n"
            "Retired Army Brigadier General Ty Seidule, the commission's vice chair, shared "
            "these sentiments in a phone interview on Wednesday.\n"
            "True American heroes... who uphold the ideals of our great nation should be "
            "honored at any time in their lives, he said.\n"
            "However, more than only the names were altered. More than 1,100 Defense Department "
            "items, from the USS Chancellorsville to street names, had their labels deemed "
            "worthy of reevaluation by the Naming Commission, changing the memorial landscape "
            "of military stations around the United States.\n"
            "Edited by Newsbreak Contributor Denys Shybinskiy\n"
            "Source\n"
            "output:"
        ),
        draft=(
            "On Friday the Army renamed a base just outside Augusta, formerly named after "
            "Confederate general John Brown Gordon, in honor of Dwight D. Eisenhower, "
            "completing its final installation-level renaming. The change ends a process that "
            "began when Congress set up the bipartisan Naming Commission in the fiscal 2019 "
            "defense policy bill to rename military sites and objects honoring Confederates. "
            "Army Secretary Lloyd Austin said the process arose from the unrest that followed "
            "George Floyd's killing in 2020, and members of Eisenhower's family attended the "
            "ceremony."
        ),
        feedback=(
            '- "fiscal 2019": the article says Congress established the Naming Commission in '
            "the fiscal 2021 defense policy bill.\n"
            '- "Army Secretary Lloyd Austin": the article says the statement came from Army '
            "Secretary Christine Wormuth."
        ),
        revised=(
            "On Friday the Army renamed a base just outside Augusta, formerly named after "
            "Confederate general John Brown Gordon, in honor of Dwight D. Eisenhower, "
            "completing its final installation-level renaming. The change ends a process that "
            "began when Congress set up the bipartisan Naming Commission in the fiscal 2021 "
            "defense policy bill to rename military sites and objects honoring Confederates. "
            "Army Secretary Christine Wormuth said the process arose from the unrest that "
            "followed George Floyd's killing in 2020, and members of Eisenhower's family "
            "attended the ceremony."
        ),
    ),
)
