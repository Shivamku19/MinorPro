"""Content for the demonstration witness reports.

IMPORTANT — PROVENANCE
----------------------
These statements are a **demonstration dataset**. They were written for this
project in our own words, reconstructing publicly documented observations of two
historical Indian landslides (dates, approximate times, locations, terrain
modifications, rainfall context, and witness categories) as reported in:

  * Geological Survey of India (GSI) Preliminary & Post-Disaster Investigation
    findings on the Malin landslide of 30 July 2014, Ambegaon, Pune District,
    Maharashtra.
  * Published geotechnical and highway-investigation records of the Kotrupi
    landslide of 13 August 2017 along NH-154, Mandi District, Himachal Pradesh.
  * Pang, H., Lo, M.K., Leung, A.Y.F. & Wu, S. (2026). "Reconstruction of
    landslide events in urban setting using LLM-based Agentic AI with multimodal
    data", Soils and Foundations 66, 101789 (open access, CC BY-NC-ND).

They are NOT verbatim transcripts of original interviews, and must not be cited
as such. Witness names are fictitious placeholders. The factual context (dates,
approximate times, observed phenomena) follows public records so that the
pipeline can be demonstrated on realistic, technically meaningful documents.
"""

MALIN_2014_HEADER = """GEOTECHNICAL INVESTIGATION — COMPILED WITNESS STATEMENTS
(DEMONSTRATION DATASET — SEE PROVENANCE NOTE)

Event:      Debris slide and mudflow at Malin Village, Ambegaon Taluka, Pune District, Maharashtra
Date:       30 July 2014
Time:       Approximately 7:30 a.m. to 7:45 a.m. IST
Casualties: 151 fatalities, 44 houses buried
Compiled:   Post-event structured interviews with surviving residents, nearby
            farmers, milk collectors, bus staff, and rescue responders.
            22 accounts were compiled: 3 from injured survivors, 15 from
            residents and neighbours in adjacent hamlets, and 4 from local
            school, revenue, and road-maintenance personnel.

PROVENANCE NOTE: This document is a demonstration dataset prepared for the
Landslide Investigation AI project. The statements below were written for this
project and reconstruct publicly documented observations of the 30 July 2014
Malin Village landslide. They are not verbatim transcripts of original
interviews. Witness names are fictitious placeholders.
"""

# (number, name, identity, [statement paragraphs])
MALIN_2014_WITNESSES = [
    (
        1, "Mr Tukaram Bhalerao", "surviving resident",
        [
            "At about 7:35 a.m. on 30 July 2014 he stepped outside his house at the lower edge of Malin Village to check the drainage ditch during the downpour.",
            "He noticed thick yellowish muddy water rushing down the upper paddy terraces and carrying small stones across the footpath.",
            "Moments later a massive wall of mud, boulders, and uprooted trees came down the hillside and buried the central cluster of houses within seconds.",
            "He was knocked down by the edge of the flow and managed to cling to a fence post until neighbours pulled him clear.",
        ],
    ),
    (
        2, "Ms Sunita Lembhe", "local resident",
        [
            "At about 7:15 a.m. on 30 July 2014 she was preparing morning tea when she heard a strange cracking noise from the hill slope behind Malin Village.",
            "She looked up towards the terraced fields and saw muddy water gushing out of two fresh fissures in the soil.",
            "By about 7:40 a.m. the upper terrace slumped forward in one mass, and she shouted to her family to run towards the road.",
        ],
    ),
    (
        3, "Mr Rameshwar Potkule", "injured resident",
        [
            "He was inside his dwelling near the middle lane of Malin Village at the time of the failure on 30 July 2014.",
            "He first heard a low rumbling sound like continuous thunder coming from the upper ridge.",
            "Seconds later the back wall collapsed under wet debris, trapping him beneath roof timbers and thick mud until rescue teams excavated the rubble.",
            "He stated that heavy rain had been falling almost continuously since the previous afternoon.",
        ],
    ),
    (
        4, "Ms Kavita Zanjare", "neighbouring hamlet resident",
        [
            "She was walking along the approach road below Malin Village shortly before 7:30 a.m. on 30 July 2014.",
            "She noted that the hillside stream was unusually swollen and dark brown with suspended clay, though no landslide had occurred yet.",
        ],
    ),
    (
        5, "Mr Dnyaneshwar Gabhale", "local farmer",
        [
            "At about 7:30 a.m. on 30 July 2014 he heard a loud roaring sound from the slope above Malin Village while tending cattle on the opposite ridge.",
            "He saw the flattened agricultural benches near the crest break apart and slide rapidly downhill, turning into a fast mudflow.",
            "He also stated that several large trees on the upper slope had been cut down over the preceding years to level terraces for cultivation. In his view clearing the vegetation and flattening the hill left the soil loose and unprotected.",
        ],
    ),
    (
        6, "Mr Prakash Hinge", "state transport bus driver",
        [
            "At about 7:45 a.m. on 30 July 2014 he reached the junction near Malin Village on his morning bus route and had to halt because debris had blocked the approach track.",
            "He first saw tall trees tilting and shaking continuously near the upper scarp before a second mass of saturated soil slid down into the valley.",
            "He noted that intense monsoon rainfall had persisted throughout the night of 29 July 2014 and eased only briefly just before the collapse.",
        ],
    ),
    (
        7, "Ms Alka Pokharkar", "milk collector",
        [
            "At about 7:05 a.m. on 30 July 2014 she walked past the upper footpath of Malin Village and noticed muddy water seeping steadily from the toe of a newly cut earthen embankment.",
            "By 7:40 a.m., when she reached the higher bend along the valley road, she heard a loud thunderous bang and saw dust and mist rising where the houses had stood.",
            "She saw water running in sheets across the freshly exposed landslide scar.",
        ],
    ),
    (
        8, "Mr Vitthal Kale", "local shopkeeper",
        [
            "At about 6:45 a.m. on 30 July 2014 he opened his small tea stall on the approach road and noticed nothing unusual except continuous heavy rain.",
            "At about 7:40 a.m. he heard a loud cracking sound followed by a deep rumble, and saw thick mud and boulders sweeping across the lower settlement.",
            "There was steady rainfall at the time, and visibility was reduced by hill fog.",
        ],
    ),
    (
        9, "Mr Maheshwar Wadekar", "nearby resident",
        [
            "At about 7:35 a.m. on 30 July 2014 he felt a slight tremor in the ground beneath his courtyard across the stream from Malin Village.",
            "Looking across, he saw that the upper hillside and retaining bunds above Malin Village had collapsed completely, burying nearly forty homes.",
            "Water was gushing out of a broken spring line exposed in the mid-slope scar.",
        ],
    ),
    (
        10, "Mr Santosh Kokate", "local farmer",
        [
            "At about 6:15 a.m. on 30 July 2014, while inspecting his lower bunds, he saw yellowish muddy water seeping from cracks in the soil along the base of the upper terrace.",
            "The seepage zone extended roughly 15 to 20 feet wide and discharged turbid water onto the footpath.",
            "He had observed minor muddy seepage at the same slope during heavy monsoon showers in previous years, though never in such volume.",
        ],
    ),
    (
        11, "Mr Balasaheb Kengale", "earthworks contractor worker",
        [
            "He stated that in the months before July 2014 mechanical levelling and bench-cutting works had been carried out on the upper slope to convert steep hillside land into flat paddy plots.",
            "He did not observe major wall failures during those dry-season works, though natural surface drainage channels had been filled in.",
        ],
    ),
    (
        12, "Mr Nitin Jadhav", "passer-by",
        [
            "Two or three days before 30 July 2014, during heavy monsoon rain, he noticed muddy water spilling over the terrace risers and flooding the lower path at Malin Village.",
            "At about 7:20 a.m. on 30 July 2014 he saw small clods of wet soil and loose stones rolling down from the upper embankment.",
            "Shortly after he crossed the culvert towards the main road, he heard the roaring sound of the landslide behind him.",
        ],
    ),
    (
        13, "Ms Vandana Shinde", "primary school teacher",
        [
            "She was preparing to leave for the local school on the morning of 30 July 2014 and recalled continuous heavy rainfall through the early hours.",
            "She heard a loud rumble from the direction of Malin Village at around 7:40 a.m. and learned minutes later that the slope had buried the settlement.",
        ],
    ),
    (
        14, "Mr Ganpatrao Thorat", "local farmer",
        [
            "Two or three days before 30 July 2014 he noticed open ground cracks running across the upper slope behind Malin Village, roughly perpendicular to the downhill direction.",
            "At about 6:30 a.m. on 30 July 2014 he saw rainwater pouring directly into those cracks instead of draining away along the surface.",
        ],
    ),
    (
        15, "Mr Kishore Bhosale", "local resident",
        [
            "At about 6:00 a.m. on 30 July 2014 he observed a slumped hollow about 2 metres wide near the upper edge of the terraced slope above Malin Village.",
            "At the same time he saw turbid brown water discharging from several points along the mid-slope, whereas on ordinary rainy days only clear runoff flowed down the hill.",
            "There was steady rain at the time of his observation.",
        ],
    ),
    (
        16, "Ms Rekha Gavhane", "local resident",
        [
            "She stated that on the afternoon of 29 July 2014 the footpaths inside Malin Village were waterlogged and slippery with red-brown clay, which residents initially thought was normal monsoon runoff.",
            "She did not notice structural cracking in the houses before the morning of 30 July 2014.",
        ],
    ),
    (
        17, "Mr Sudhakar Mandlik", "neighbouring farmer",
        [
            "He recalled that during the intense rains of 29 July 2014 sheets of muddy water were running down the hillside above Malin Village in several places.",
            "He noticed that a blocked culvert near the upper terrace had diverted runoff onto the unlined soil slope, though nobody reported it to the revenue office that evening.",
        ],
    ),
    (
        18, "Mr Harishchandra Pawar", "forest guard",
        [
            "He described the gradual clearing of native trees and scrub along the upper ridge above Malin Village for terraced farming and firewood.",
            "He considered that removing deep-rooted tree cover had reduced the stability of the thick weathered basaltic soil mantle during prolonged monsoon saturation.",
        ],
    ),
    (
        19, "Mr Pandurang Sable", "village revenue worker",
        [
            "During the heavy monsoon spell in late July 2014 local officials checked water levels in the nearby Dimbhe reservoir and roadside culverts.",
            "On 29 July 2014 the approach road was checked at 9:00 a.m. and 2:00 p.m., and minor roadside slush was cleared without signs of deep slope failure.",
            "At about 5:30 a.m. on 30 July 2014 he noticed unusually muddy discharge emerging from the hillside drain near the village entrance.",
        ],
    ),
    (
        20, "Mr Arvind Kulkarni", "block road inspector",
        [
            "He confirmed that routine road inspection logs up to 29 July 2014 recorded roadside waterlogging along the Ambegaon valley route but no formal report of cracking on the Malin Village hillside.",
            "He noted that the unlined agricultural terraces above the hamlet fell outside highway retaining-wall maintenance.",
        ],
    ),
    (
        21, "Ms Pallavi Deshpande", "local health worker",
        [
            "She was at the primary health sub-centre nearby on the morning of 30 July 2014 and heard a loud thunderous sound at about 7:40 a.m.",
            "When word arrived from the bus driver that Malin Village was buried under mud and rubble, she immediately contacted emergency services and district authorities.",
        ],
    ),
    (
        22, "Mr Somnath Bhor", "injured survivor",
        [
            "He was standing in his doorway at about 7:35 a.m. on 30 July 2014 when he heard a sharp snapping noise and saw wet earth and boulders surging down the slope.",
            "He was struck by debris and partially buried up to his waist, and was rescued by villagers and NDRF personnel. He stated that the debris consisted of saturated red-brown mud, weathered rock fragments, masonry blocks, and uprooted tree trunks.",
        ],
    ),
]

KOTRUPI_2017_HEADER = """GEOTECHNICAL INVESTIGATION — COMPILED WITNESS STATEMENTS
(DEMONSTRATION DATASET — SEE PROVENANCE NOTE)

Event:      Kotrupi landslide along NH-154, Padhar, Mandi District, Himachal Pradesh
Date:       13 August 2017
Time:       Approximately 12:20 a.m. to 1:15 a.m. IST
Context:    Massive rainfall-triggered debris flow above National Highway 154
            that washed away roughly 250 m of roadway and swept two buses and
            roadside structures into the gorge; 46 fatalities reported.

PROVENANCE NOTE: This document is a demonstration dataset prepared for the
Landslide Investigation AI project, reconstructing publicly documented
observations in our own words. It is not a verbatim transcript. Witness names
are fictitious placeholders.
"""

KOTRUPI_2017_WITNESSES = [
    (
        1, "Mr Thakur Singh", "local resident",
        [
            "In the days before 13 August 2017 there had been heavy monsoon rain and localized cloudburst conditions across the Padhar valley in Mandi District.",
            "On the evening of 12 August 2017 he observed muddy water and gravel washing across NH-154 below the steep Kotrupi slope.",
        ],
    ),
    (
        2, "Mr Rajeev Chauhan", "highway maintenance worker",
        [
            "He stated that tension cracks and minor rockfalls had been noticed on the upper hillside above Kotrupi Road some days before the main collapse.",
            "The cracks widened during the continuous rain on 12 August 2017, and small debris had already obstructed one lane near the tea stall.",
        ],
    ),
    (
        3, "Mr Hemraj Verma", "bus passenger survivor",
        [
            "At about 1:10 a.m. on 13 August 2017, while the bus had stopped briefly at the Kotrupi roadside halt, he heard a deafening roaring sound from the cliff above.",
            "He saw a huge mass of saturated soil, boulders, and uprooted pine trees surge down the slope at high speed.",
            "The debris flow swept away nearly 250 metres of NH-154 and pushed two buses and roadside vehicles down into the valley.",
        ],
    ),
    (
        4, "Ms Asha Kumari", "local resident",
        [
            "She reported that muddy water had been overflowing blocked hillside drains and running across the road surface for several hours before midnight on 12 August 2017.",
            "She described the rain that night as an intense downpour accompanied by thunder.",
        ],
    ),
    (
        5, "Mr Deshraj Thakur", "tea stall owner",
        [
            "He felt the ground vibrate beneath his roadside structure shortly before 1:15 a.m. on 13 August 2017 and heard a sound like continuous thunder.",
            "He managed to run clear moments before debris crushed the stalls along the highway.",
        ],
    ),
    (
        6, "Mr Vikramjit Katoch", "emergency responder",
        [
            "He arrived at Kotrupi before dawn on 13 August 2017 and described a massive fan of mud, rock blocks, and shattered timber completely severing NH-154.",
            "Rescue operations by NDRF, SDRF, police, and army units continued for several days amid unstable loose debris and persistent rain.",
        ],
    ),
    (
        7, "Mr Mohan Lal", "local resident",
        [
            "He recalled that the Kotrupi hillside had experienced recurring slips during intense monsoons in earlier decades, including August 1977, 1997, and 2007.",
        ],
    ),
    (
        8, "Ms Savita Devi", "local resident",
        [
            "She lived on the safer opposite ridge and assisted survivors and rescue teams with shelter and water after the highway collapse.",
        ],
    ),
]

# A professional-engineer style reference summary, used ONLY as the reference
# text for the ROUGE / BERTScore evaluation (the paper uses a published report
# summary for the same purpose). Written for this project from public records.
MALIN_2014_REFERENCE_SUMMARY = """The landslide occurred between approximately 7:30 a.m. and 7:45 a.m. IST on 30 July 2014 at Malin Village in Ambegaon Taluka, Pune District, Maharashtra. A saturated slope of weathered soil and rock above the settlement failed catastrophically as a rapid debris slide and mudflow, burying roughly 44 houses and causing 151 fatalities.

In the days preceding 30 July 2014, the area experienced intense and prolonged monsoon rainfall. Two to three days before the failure, local residents observed open ground cracks running across the upper slope behind the village, as well as muddy runoff spilling over terraced risers and flooding lower footpaths. On 29 July 2014, heavy downpours continued throughout the afternoon and night, producing sheet flow across the hillside and diverting runoff from a blocked culvert onto unlined soil.

Witnesses also documented extensive human modification of the upper slope prior to the disaster. Mechanical levelling and bench-cutting works had flattened steep hillside terrain into agricultural terraces, filling in natural drainage lines and removing deep-rooted native trees. Routine road inspections up to 29 July 2014 recorded roadside waterlogging along the valley approach but did not identify deep slope instability on the unlined hillside above the village.

Early warning signs escalated rapidly on the morning of 30 July 2014. Between 5:30 a.m. and 6:30 a.m., residents and a village revenue worker observed unusually turbid muddy discharge emerging from hillside drains, seepage from cracks along the base of the upper terrace, rainwater pouring directly into open ground fissures, and a slumped hollow roughly 2 metres wide near the upper terrace edge. Around 7:05 a.m. to 7:20 a.m., witnesses saw yellowish muddy water seeping from cut embankments, swollen brown streams, and clods of wet soil and loose stones rolling downhill.

The main failure struck between about 7:30 a.m. and 7:45 a.m. Witnesses heard sharp snapping and cracking noises followed by a loud thunderous roar, accompanied by slight ground tremors and trees tilting and shaking continuously near the scarp. The upper terraced benches broke apart and transformed into a fast-moving mass of saturated red-brown mud, weathered rock fragments, masonry blocks, and uprooted trunks that engulfed the village within seconds.

Water was prominent throughout the failure: witnesses observed muddy water gushing from fresh fissures just before collapse and water running in sheets across the newly exposed scar and spring lines immediately afterward. The evidence indicates a rainfall-induced progressive slope failure aggravated by slope terracing, deforestation, disrupted surface drainage, and rapid subsurface infiltration through pre-existing ground cracks. Confirmation of the detailed failure mechanics requires geotechnical ground investigation and slope stability analysis.
"""
