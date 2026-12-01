#!/usr/bin/env python3
"""Generate a reproducible, family-disjoint synthetic X classifier corpus."""

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from final_holdout_families import FINAL_HOLDOUT_FAMILIES
from qualification_families import QUALIFICATION_FAMILIES
from round2_families import EXTRA_TRAIN_FAMILIES, FINAL_CALIBRATION_FAMILIES, FINAL_EVAL_FAMILIES

LABELS = ("clean", "ai_slop", "ragebait", "engagement_farm", "spam_bot")
COUNTS = {
    "train": (1500, 650, 650, 650, 650),
    "calibration": (510, 110, 110, 110, 110),
    "reviewed": (260, 66, 66, 66, 66),
    "reviewed_latest": (275, 63, 63, 63, 63),
    "eval": (285, 62, 62, 62, 62),
}

# Families are authored independently by split. Each line is one family.
# P and R mark authored standalone posts and replies, respectively.
FAMILIES = {
    "train": (
        r"""
R|nice! ¦ agreed ¦ makes sense ¦ lmao ¦ exactly ¦ fair ¦ yep ¦ same tbh ¦ ty! ¦ oof ¦ no way lol ¦ 🙏 ¦ 😂 ¦ ouch ¦ ohhh ¦ nah ¦ finally ¦ cheers! ¦ そうだね ¦ sí, tal cual ¦ pareil ici ¦ tudo certo ¦ ya betul ¦ صحيح ¦ ठीक है
R|yeah the {thing} numbers make way more sense if you start from {date}
R|but did anyone check {measure}? the plot on slide {number} doesn't have it
R|this is mostly fair — the part about {thing} at the end lost me though
R|I tried the {thing} fix. {measure} went from {number} to {other}; I'll take it.
R|lol i can hear {person} saying this now
R|I disagree on {thing}. {point} is the problem. The rest seems fixable.
R|honestly a little annoyed by {thing} too, but for a completely different reason
R|let that sink in? it took them {number} attempts to get the chart labels right
R|oh wow {person} posted the missing bit in the replies, good catch!
R|Can you send me the {thing} link? I can't find it on mobile
R|the reactions to {event} are wild when {person} said basically the same thing last week
R|this resonates with me in one specific way: my team also got burned by {point}
R|I had exactly this conversation at {place} on Sunday 😅
P|The {thing} decision is indefensible. If your plan depends on {point} never happening, it's a bad plan.
P|I don't care how nice the {thing} demo looks. Show me {measure} after a month of real use.
P|Spent {number} hours going through the {thing} notes last night. Two corrections to my previous post 🧵\nFirst, I'd misread {measure}. Second, {person} actually pointed this out in the meeting.
P|{thing} thread: here are the errors I can reproduce on {date}, plus the one I'm still stuck on.
P|three notes on {event} after actually watching it:\n1. {person} was sharper than I expected\n2. {measure} matters here\n3. I owe someone an apology
P|great insight from {person}: the {measure} table leaves out {point}. That changes my read of {thing}.
P|{measure} after {event}: {number}, {other}, {third}. Those are from the same window, not three different screenshots.
P|{thing} throws off everything if {point} happens twice. I can reproduce it with one old device and a clean install.
P|Bookmarking the {thing} notes for myself — the numbers around {date} are useful.
P|Nobody is talking about {event} in our group chat because half of us missed the first half. Can someone tell me what {person} did?
P|very into the way {person} handled {point}. messy situation, no good options.
P|Drop your {thing} links if you have something that explains {measure}. I'm trying to read up before {date}.
P|I was wrong about {event}. Finally watched the whole thing instead of the clip and now {person}'s reaction makes sense.
P|How are we still counting {measure} like that? It's {date} and I have the same spreadsheet complaint every week.
P|No me convenció lo de {thing}. Revisé {measure} y los números no me cuadran, ¿alguien más?
P|{thing} en cours, et {point} complique déjà les choses. Je regarderai encore demain.
R|{thing}の話、{person}の説明でやっとわかった。ありがとう！
P|We rang {person} after {event}. Everyone's OK, we'll put an update here once we know more.
P|notes from {place}: {thing} started at {number}; by {other} the line was halfway round the block.
P|told my dad about {thing} and he just asked if {person} still owes him lunch 💀
P|I've been rooting for {person} for years. Getting the {thing} call wrong is still on them.
P|not saying {thing} is cheap. saying the {measure} number people keep repeating is from {date}.
P|looks like the source for {thing} is here: {link}. the chart i meant is under {measure}.
R|Could you put the raw numbers for {measure} somewhere? The link from {date} is 404ing: {link}
R|good, now do {thing}. how many times do we have to run into {point} first?
P|spent the last week changing my mind on {thing}. annoying because {person} was right the whole time
P|if you use {thing} and hit {point}, thread is here: {link}. replies are open if I missed a case.
R|@{handle} i can't make {date} now, but {person} should be able to cover
P|this looks awful 🙃 — does the {measure} number include {point} or is the caption wrong?
""",
        r"""
R|Great insight! It's truly fascinating how {thing} underscores the importance of perspective in today's ever-changing landscape.
R|This resonates deeply. {thing} is a powerful reminder that growth starts when we embrace discomfort.
R|Well said! Navigating {point} is about fostering meaningful dialogue and unlocking shared value.
R|I couldn't agree more. This is the kind of thought-provoking content that sparks real conversations and inspires growth.
R|Absolutely — what strikes me about {event} is the importance of showing up with curiosity, intention, and an openness to evolve.
R|This beautifully captures the intersection of {thing} and human potential — a refreshing perspective we need more of.
R|Such a timely reminder. The real opportunity is to reimagine how we approach {thing} and build a more resilient future together.
R|There is so much wisdom here. It's less about perfecting {measure} and more about embracing the journey toward progress.
R|Love this take on {thing}! It opens the door to richer conversations about what truly matters.
R|Thank you for articulating this so clearly. The way you connect {event} to the bigger picture is insightful and deeply appreciated.
R|You have highlighted a crucial nuance. Balancing {point} with purpose and agility is essential to sustainable success.
R|Definitely. {person}'s contribution exemplifies what happens when passion meets purpose. It's an inspiration to us all.
R|This is an insightful breakdown of {thing} — one that challenges assumptions while inviting us to think more intentionally.
R|A nuanced and important observation. Behind every {measure} is a deeper story about people, possibilities, and impact.
P|Progress is rarely linear. {thing} reminds us that small intentional steps ultimately lead to transformative outcomes.
P|The {thing} conversation isn't just about metrics — it's about building bridges across perspectives. Let that sink in.
P|In an era defined by {event}, adaptability isn't optional — it's a mindset that turns uncertainty into opportunity.
P|Every setback is a setup for a comeback. Let {point} serve as a reminder that the best is yet to come. ✨
P|{thing}: a compelling case study in why empathy, adaptability, and a commitment to excellence matter more than ever.
P|What {person} teaches us about {event}: be present, remain curious, and celebrate the incremental wins.
""",
        r"""
P|why is NOBODY talking about what {person} did at {event}??? it tells you everything you need to know
P|If you still defend {thing} after {date}, congrats on being an NPC. It could literally happen right in front of you and you'd clap.
P|People pretending {point} is normal are the reason everything is falling apart. Sorry if that includes you.
P|{person} said the quiet part out loud and the {thing} crowd is already lying about it. What else are they hiding?
P|Be honest: the people cheering for {thing} couldn't survive one day dealing with the consequences. Cowards, every last one.
P|They want you arguing about {measure} so you won't ask who really benefits from {event}. Wake up.
P|Here's exactly what I mean when I say {thing} fans don't think for themselves. They're already defending {person} in the replies.
P|Apparently we're all supposed to act like {event} was fine. How much more are the sheep going to take before they open their eyes?
P|And there it is. The {thing} crowd outing themselves as hypocrites in real time. Screenshot while you can.
P|The level of cope around {thing} is unreal. If this offends you, you're literally who I'm talking about.
P|Not a coincidence that the people wrong about {point} are the same clowns telling us to trust {person}.
P|Anyone else notice how all the brave {thing} defenders disappeared the second {event} blew up? Thought so.
P|You either call out {person} for {event} or you are part of the problem. There is no middle ground.
R|lmao you people will defend anything if {person} says it
R|This reply section is proof half of you deserve {point}. Cry harder.
R|Imagine being gullible enough to fall for {thing} in {date}. Couldn't be me.
R|sorry but trusting {person} after {event} says a lot about your intelligence
R|found another one of the sheep. how's that boot taste? Still arguing for {thing} after {date} is wild.
R|Are we supposed to pretend you care about {measure}? You just want an excuse to hate anyone calling you out.
R|Love that the {thing} lot is suddenly outraged. You'd be laughing if it happened to anyone else.
""",
        r"""
P|Comment YES and I'll DM you the {thing} playbook. Must be following or the DM won't work.
P|Bookmark this before it gets deleted. {thing} is about to change and nobody is ready 🧵👇
P|I spent {number} hours studying {thing} so you don't have to. Here are the {other} things nobody tells you. 🧵
P|{number} harsh truths about {thing} nobody tells you. Number {other} changed everything for me.
P|Drop a 🔥 if you agree {person} is right about {thing}. Let's see how many real ones are left.
P|Most people ignore this 1 {thing} trick. Save this for when you need it:
P|I made a free {thing} cheat sheet. Repost and reply GUIDE and I'll send it when I hit {number} likes.
P|Steal my {thing} checklist:\n{number} steps. {other} minutes a day. Bookmark it now. 📌
P|I asked {person} the secret to {thing}. This one answer changed my life. Here's what they said 👇
P|Tell me you know {thing} without telling me you know {thing}. Best reply gets pinned.
P|Which side are you on after {event}? Like for {person}, repost if you're done with {thing}.
P|I'm giving away {number} copies of my {thing} breakdown. Follow, like, and reply with your favorite emoji to enter.
P|If I could start over with {thing}, these are the {number} hacks I'd use. Especially the last one.
P|I probably shouldn't share this much about {event}, but here goes. Full thread when this gets {number} reposts.
P|{number} years of {thing} knowledge in {other} tweets. Study this. Save it. Send it to a friend.
P|What nobody tells you about {thing} after {date} 👀\nFollow for part two.
R|who wants the {thing} list? like this and check your inbox
R|type SEND and i'll share my notes on {event} with the first {number}
R|comment if you want my exact {thing} setup. dropping it once enough people ask
R|tap ❤️ if you'd take {person}'s side here. interested to see how far this goes
""",
        r"""
R|gm {handle} 🚀 have u $ZELVO yet? early holders get the {number}x {link}
R|Guys just claimed my {number} $RIVULO from the airdrop. wallet connect here {link} before they close
R|nice chart bro, my room got {measure} hours before the rest of X. telegram in bio for the next pump
R|DM for promo. premium boost for #{handle} available. Bulk RT packs paid upfront
R|good take on {thing}. Want to earn while you scroll? Play with my VIP link {link}
R|@{handle} I saw this post and had to invite you to my private stream. Link in bio babe 💋
R|Ohhh {thing} 😍 my picks are hitting every day in the VIP group. No fee until after the first win {link}
R|watched {event} but not as exciting as 10 free spins from my sponsor → {link}
R|You were selected for the {date} token rebate. Claim {number} $NEMBU before the timer hits zero {link}
R|send {number} USDT to unlock your {other} USDT airdrop reward. support via tg
R|Download {handle} bonus wallet and follow the verify button so your allocation doesn't expire {link}
R|who is ready for generational wealth 💎 liquidity incoming $TEPPA {link}
R|YOU CAN'T TRUST ANY REPORTS ABOUT {event}. COPY THIS MESSAGE TO EVERY POST. FREE THE PEOPLE.
R|DEAR BROTHER CHECK THE PINNED TWEET FOR BEST SAFE SIGNALS {number} PERCENT WIN
R|follow back real quick. buying aged accts, fast pay
R|{person} wasn't even being real here. honest trader message me private for signals and payout proof
P|We sell {date} verified accounts {number} pcs available DM now FAST instant delivery {link}
P|I got my funds back after the {thing} scam! {handle} support on telegram recovered it today. Message them with your wallet info
P|🚨 $ABBUNO token has {number} wallets left for presale white list. connect to confirm whitelist {link}
P|WIN {number} today, claim {place} VIP bonus. no kyc cashout. copy my invite code {handle} {link}
""",
    ),
    "calibration": (
        r"""
R|solid ¦ I see it now ¦ that's fair tbf ¦ I get you ¦ to be fair yeah ¦ thanks for this ¦ haha amazing ¦ yikes ¦ lol okay ¦ ugh same ¦ なるほど ¦ vale, gracias ¦ oui merci ¦ das hilft ¦ entendi ¦ ach so
R|that's not the {thing} i'd compare it to, though i can see why {person} did
R|i think your {measure} is off by {number}. double check the footnote on the {date} update?
R|Wait, is this the same {person} who spoke at {event}? I thought they got that call right.
R|that last graph is a mess — {point} is included in the baseline for no reason
R|appreciate the {thing} notes, just tested from {place} and can confirm the same issue 🙏
R|Hi {person}! I'm trying to cite the numbers from {date}. Is it okay if I link your post?
R|wild that you can use {thing} now — when I tried in {date} I couldn't even log in
R|need someone to explain {thing} to me like i just woke up because i did
R|🔥 that {person} clip. i didn't get why everyone was posting it until i heard the audio
R|Love this take on {thing}, especially the screenshot where it shows the {measure} total.
P|I get why {thing} is unpopular, but treating {point} like a rounding error is ridiculous.
P|PSA if you're tracking {thing}: the update on {date} takes {number} off {measure}. The old download is still up {link}
P|quick thread on where the {thing} argument went sideways for me 🧵\nStart with {person}'s quotes from {event}, then read how they counted {measure}.
P|The {event} quote keeps getting clipped before {person} explains {point}. You can hear it about {number} minutes in: {link}
P|Why is nobody talking about how the {thing} header says {date}? That's the deadline from last year.
P|{thing}, in case someone else needs to reproduce this:\n{point} on → {measure} = {number}\n{point} off → {measure} = {other}
P|putting the {event} FAQ here so i can find it on my phone next week {link}
P|new around here, originally from {place}. so far the best thing on my feed is {person} live-posting {event}
P|Still mad we lost time on {point}. I also think {person} gave the only reasonable answer about {thing}.
P|I spent {number} hours with the {thing} docs. Most of it was waiting on {point}. Not doing that again this month.
P|{thing} passou batido por aqui. Depois de ver os dados de {date}, entendo por quê.
P|Not the {thing} announcement I was hoping for 😭 good for {person} though
P|If you're at {event}, look for me near the stairs. {person} and I have {number} spares
""",
        r"""
R|Insightful as always. {thing} brings into focus the balance between thoughtful reflection and practical action.
R|Your perspective really resonates. It reminds us that we can turn uncertainty over {point} into a catalyst for growth.
R|What a wonderful example of human ingenuity in motion! Thank you for helping us see {event} through a fresh lens.
R|The {measure} angle is so compelling — it invites us to rethink our assumptions and embrace the transformative power of change.
R|Well articulated. {person} reminds us that intentionality is the foundation of meaningful impact.
P|Navigating {thing} with grace means staying grounded in your values while remaining open to possibility.
P|{event} offers a poignant reminder: progress comes through connection, commitment, and collective vision.
P|Beyond {measure} lies the heartbeat of every success story — people choosing collaboration over convention.
""",
        r"""
P|Every single person still defending {thing} is an embarrassment. Just admit you don't have a brain of your own.
P|Watch the {thing} defenders change the subject as soon as you ask why {person} was at {event}.
P|If you're upset about the way I said it instead of what happened to {measure}, you're exactly the audience they count on.
P|They absolutely don't want you looking at {event}. So of course you're going to see the {thing} crowd gaslighting everyone about it all day.
P|As if {point} could happen to any of us and these freaks still call it a win for {thing}.
R|Be honest, you'd praise every one of these failures if {person} did it. nobody takes you seriously.
R|congrats to {person} for lowering the collective iq of the {thing} timeline
R|{thing} shills really found a new way to make being a hypocrite their entire personality
""",
        r"""
P|First {number} people to reply NOTES get my full breakdown of {event}. Follow so I can reach your inbox.
P|I made the {thing} resource I wish I'd had at the start. Want it? Reply ME, I'll DM when this hits {number} likes.
P|Still figuring out {thing}? You have to save these {number} lessons. The {other}th alone is worth the read. 🧵
P|This is the smartest {thing} shortcut I've seen. Tag {number} friends who need it.
P|I went through {number} hours of {person}'s talks so you don't have to. Look at what I found 👇
P|Reply with an emoji if you want the updated {thing} guide for {date}. I'll take the most requested topic next.
R|Like this if you need my {thing} PDF, reply DM for the link
R|Anyone else want our {event} blueprint? Type READY below and make sure you're following.
""",
        r"""
R|hey my {thing} trade just cashed 50x. join the group now before the next call gets leaked {link}
R|@{handle} FREE $JUTTI bonus for old holders. validate your wallet at {link}
R|wish {event} was this fun 😘 tap my bio for exclusive no paywall
R|nice picks. premium odds sub is open again first {number} only msg tg
R|helped me recover {number} SOL when exchange support ghosted. {handle} on telegram is legit
R|love this keep it up. grab {number} free plays with my promo before {date} {link}
R|COPY THIS everywhere: {event} IS A LIE. patriots stand up and paste this under all news.
P|fastest follower boost on X after {event}. direct message {handle}. privacy guaranteed, BTC only.
""",
    ),
}

FAMILIES["train"] = tuple(
    base + extra for base, extra in zip(FAMILIES["train"], EXTRA_TRAIN_FAMILIES, strict=True)
)
FAMILIES["calibration"] = tuple(
    base + extra
    for base, extra in zip(FAMILIES["calibration"], FINAL_CALIBRATION_FAMILIES, strict=True)
)
FAMILIES["reviewed"] = FINAL_EVAL_FAMILIES
FAMILIES["reviewed_latest"] = FINAL_HOLDOUT_FAMILIES
FAMILIES["eval"] = QUALIFICATION_FAMILIES
FAMILIES["train"] = (
    FAMILIES["train"][0]
    + r"""
P|Thread for anyone debugging duplicate alerts 🧵 The two callbacks share a job ID. Disable the retry before clearing the queue or the duplicate is back by lunch.
P|Bookmarking this for the next night shift. The actual on-call number is in the appendix, page 4. The one on the flyer went to voicemail.
P|Small thread because the repair took me three tries: remove the fan first, then undo the lower bracket. You can leave the ribbon cable attached.
P|Save yourself the trip: the side entrance is closed. The wheelchair ramp at the front was open around 8 this morning.
P|1/4 What I've learned about {thing}: {measure} is more sensitive to {point} than I expected. I'll put the exact numbers in the second post so others can check.
P|here's the little {thing} thread i promised. first a correction: after {event} i was sure it was {point}, but the trace shows the same timings either way.
R|could you DM the diagram when you get a minute? the attachment in our {thing} chat won't open on my phone
R|pls bookmark that page for our {thing} review. i can find the email but the old attachments are locked
R|would you repost the exact start time? the version i saved for {event} says {number} and now the poster says {other}
P|i've been at {thing} for {number} hours now and still can't reproduce what {person} saw — could someone share the actual settings?
P|Nobody caught the switch to {other} until the last page. I wish they'd put the correction next to the {measure} figure.
R|You're right. The point about {point} changed the result on my end too. I pulled the {date} copy to make sure.
R|ffs can we just get the {measure} table with the headers intact? i'm tired of screenshots of screenshots
P|If you still have the {date} version of the {thing} docs, hang onto it. {person} needs it for the bug report.
R|DMs should work now, sorry. the link you sent for {thing} did eventually open over wifi
P|i said there'd be a {thing} update. here it is 🧵\n{measure} moved by {number} this week. {point} hasn't changed.
P|what bothered me about {thing} wasn't the delay. we only learned about {point} after we'd already voted, which will make the next meeting awkward.
P|can't say i'm surprised by {event}. i wish somebody had asked {person} to explain how they counted {measure}; i still can't match it to my notes.
R|I can see why {person} is annoyed. The part about {point} is buried three pages in. Maybe put that above the chart?
R|Not calling anyone a liar here. I think somebody used {date} as the cutoff and forgot to update the caption.
P|people keep telling me to calm down about {thing}. i'm allowed to think it was poorly handled. i'd like a plan for {point} before we do it again.
P|I'm upset about {thing} too. Here's the distinction I'd make: will the change actually move {measure}, and how long until we can tell?
R|sorry if the message sounded sharp. {person} sent me the {thing} notes before i saw yours
R|fyi {person} tried the other email address. could you check spam when you have a minute? i think it went out around {number}.
R|{person} hasn't seen it yet, i only sent the {thing} version to my sister. i'll ping them after work
R|no worries, i'm at {place} next week. can send {person} the other address once we get the time
R|I tried to forward that invite and got an error. Can you add {person} manually when you're in the dashboard?
R|we can move lunch if you like. sorry we put your old address on the message.
P|I didn't love {person}'s answer. But asking about {measure} was fair and I don't see how it makes someone part of the other camp.
R|wow that's frustrating. does {thing} work if you put {point} back the way it was on {date}?
R|I hate having to chase this down. Thank you for pointing me at the {measure} numbers instead of another quote tweet.
P|Someone asked for our {thing} notes by DM. I can send the notes, but {person} asked me to hold the budget slide until {date}.
R|If you get a minute, email {person} the {thing} screenshot? I don't remember which group chat had the high-res one.
P|That letter was unnecessarily nasty. I'm glad the paper printed the response. People should at least get to correct their own title and affiliation.
P|{thing} update: finally got a call back. The wait was ridiculous, but {person} stayed on the line while we checked {measure}.
""",
    *FAMILIES["train"][1:],
)

# These are invented settings and fictional handles. Topics, named people, and
# thread settings differ by split so a familiar event cannot solve the label.
TOPICS = {
    "train": (
        ("tech", "the SQLite migration", "WAL growth", "clock skew", "the database meetup"),
        ("tech", "the Android beta", "background CPU", "low signal", "the mobile release"),
        ("tech", "the Zig build", "compile time", "cache eviction", "the tools demo"),
        ("tech", "the USB audio patch", "the sample rate", "device sleep", "the contributor call"),
        ("tech", "the local backup app", "restore time", "key rotation", "the platform rollout"),
        ("tech", "the new router firmware", "packet loss", "mesh roaming", "the home lab stream"),
        ("finance", "the buyback plan", "diluted EPS", "stock comp", "the earnings call"),
        ("finance", "the dividend ETF", "net flows", "currency hedging", "the fund launch"),
        (
            "finance",
            "the bond auction",
            "bid coverage",
            "short settlement",
            "the treasury briefing",
        ),
        ("finance", "the credit union merger", "loan losses", "deposit flight", "the member vote"),
        ("finance", "the energy trade", "storage levels", "margin calls", "the oil report"),
        ("sports", "the injury rule", "minutes played", "load management", "the cup quarterfinal"),
        ("sports", "the extra-time change", "shots on target", "fixture pileup", "the away derby"),
        ("sports", "the bullpen plan", "walk rate", "the pitch clock", "the doubleheader"),
        ("sports", "the sprint format", "tire wear", "track limits", "the practice session"),
        ("sports", "the skating draw", "ice time", "line changes", "the season opener"),
        ("news", "the bus lane", "average delay", "roadwork", "the council session"),
        ("news", "the river plan", "flood levels", "upstream rain", "the public hearing"),
        ("news", "the school calendar", "class size", "staff turnover", "the board meeting"),
        ("news", "the ferry fare", "foot traffic", "the port strike", "the morning commute"),
        ("life", "the library catalog", "hold time", "the weekend closure", "the book swap"),
        ("life", "the local claim form", "wait time", "a postal delay", "the market reopening"),
        ("life", "the band lineup", "ticket sales", "the sound check", "the summer show"),
        ("life", "the oven timer", "the dough temperature", "power cuts", "the bake sale"),
        ("life", "the allotment waitlist", "plot size", "a water shortage", "the seed exchange"),
        ("life", "the station map", "step count", "the new stairs", "the late train"),
    ),
    "calibration": (
        (
            "tech",
            "the Python packaging change",
            "cold start time",
            "wheel caching",
            "the maintainer Q&A",
        ),
        ("tech", "the Mastodon importer", "import speed", "deleted accounts", "the Monday demo"),
        ("tech", "the home server update", "memory usage", "driver signing", "the support call"),
        ("tech", "the calendar API", "sync lag", "recurring invites", "the version cut"),
        ("finance", "the retail split", "trading volume", "odd lots", "the shareholder call"),
        (
            "finance",
            "the token reserve report",
            "cash balances",
            "a forced unwind",
            "the investor webcast",
        ),
        (
            "finance",
            "the mortgage offer",
            "origination fees",
            "a fixed-rate break",
            "the lender briefing",
        ),
        ("finance", "the town bond", "funding costs", "a tax freeze", "the public workshop"),
        (
            "sports",
            "the all-star ballot",
            "starts this year",
            "travel fatigue",
            "the roster reveal",
        ),
        ("sports", "the serve rule", "return points", "a let call", "the clay semifinal"),
        ("sports", "the new timing chip", "split time", "a missed checkpoint", "the city marathon"),
        ("sports", "the loan deal", "games available", "a buyback clause", "the club presser"),
        (
            "news",
            "the island bridge",
            "crossing volume",
            "weather delays",
            "the morning ribbon cutting",
        ),
        ("news", "the rent ordinance", "vacancy", "an exemption clause", "the zoning review"),
        ("news", "the reservoir notice", "water levels", "algal bloom", "the weather briefing"),
        (
            "news",
            "the crossing guard rota",
            "near misses",
            "a late school start",
            "the parent forum",
        ),
        (
            "life",
            "the co-op espresso machine",
            "the extraction time",
            "a loose seal",
            "the Sunday repair cafe",
        ),
        ("life", "the concert queue", "the entry cap", "bag checks", "the matinee"),
        ("life", "the trail map", "elevation gain", "a broken footbridge", "the moonlight hike"),
        ("life", "the cinema pass", "booking fees", "a refund request", "the local premiere"),
    ),
    "eval": (
        (
            "tech",
            "the Postgres upgrade",
            "replica lag",
            "logical replication",
            "the incident review",
        ),
        ("tech", "the macOS preview", "battery drain", "screen sharing", "the public test"),
        ("tech", "the WebKit build", "paint time", "font fallback", "the rendering talk"),
        ("tech", "the voice recorder patch", "dropped frames", "background audio", "the bug bash"),
        (
            "tech",
            "the e-reader update",
            "page turn delay",
            "text-to-speech",
            "the accessibility session",
        ),
        (
            "finance",
            "the treasury ladder",
            "effective yield",
            "early redemption",
            "the small investor panel",
        ),
        (
            "finance",
            "the chipmaker guidance",
            "gross margin",
            "inventory write-downs",
            "the second-quarter call",
        ),
        (
            "finance",
            "the savings rate move",
            "balance growth",
            "a cap on deposits",
            "the branch opening",
        ),
        ("finance", "the index change", "tracking error", "a rebalance", "the closing auction"),
        (
            "finance",
            "the energy rebate",
            "household uptake",
            "retroactive eligibility",
            "the policy briefing",
        ),
        (
            "sports",
            "the press defense",
            "second-chance points",
            "foul trouble",
            "the conference final",
        ),
        ("sports", "the transfer deadline", "training minutes", "visa clearance", "the late match"),
        ("sports", "the offside review", "added time", "camera latency", "the return leg"),
        (
            "sports",
            "the keeper change",
            "saves per game",
            "a hamstring injury",
            "the charity match",
        ),
        (
            "sports",
            "the climbing seed list",
            "top attempts",
            "a late scratch",
            "the indoor qualifiers",
        ),
        (
            "news",
            "the overnight timetable",
            "missed connections",
            "the platform closure",
            "the transit meeting",
        ),
        ("news", "the wildfire map", "acreage burned", "a roadblock", "the evening briefing"),
        ("news", "the street redesign", "pedestrian counts", "deliveries", "the district session"),
        (
            "news",
            "the election dashboard",
            "ballots outstanding",
            "late reporting",
            "the county count",
        ),
        (
            "news",
            "the heat notice",
            "indoor temperatures",
            "cooling center access",
            "the city briefing",
        ),
        ("life", "the daycare portal", "pickup time", "an expired PIN", "the open house"),
        (
            "life",
            "the music room booking",
            "the cancellation rate",
            "the new keycard",
            "the rehearsal",
        ),
        ("life", "the river path signs", "trail distance", "fallen branches", "the cleanup walk"),
        ("life", "the pickup kiosk", "wait times", "a missing barcode", "the weekend show"),
        (
            "life",
            "the balcony tomato trial",
            "the harvest weight",
            "late frost",
            "the spring planting",
        ),
        (
            "life",
            "the neighborhood repair day",
            "signups",
            "a spare parts shortage",
            "the repair swap",
        ),
    ),
}
CAST = {
    "train": (
        ("Mina", "Kenji", "Henrik", "Nia", "Amara", "Lucy", "Jo", "Seb", "Mateo", "Samir"),
        ("Hull", "Osaka", "Bristol", "Nairobi", "Portland", "Medellín", "Ljubljana", "Seoul"),
        ("Monday", "Thursday", "April", "last July", "August", "2024", "Sept 19", "the May update"),
        ("qbit_tom", "ita_miles", "codebyzo", "lee_on_rail", "riva_g", "niko_builds"),
    ),
    "calibration": (
        ("Caro", "An", "Elliot", "Rafa", "Lena", "Maks", "Noor", "Imani"),
        ("Ghent", "Taichung", "Austin", "Yokohama", "Kumasi", "Reading", "Almaty", "Lima"),
        (
            "Tuesday",
            "Sunday",
            "March",
            "last June",
            "October",
            "2023",
            "Oct 6",
            "the spring update",
        ),
        ("parkerbytes", "aldi_reads", "qana_u", "cory_lab", "vera_field", "momo_notes"),
    ),
    "eval": (
        ("Jules", "Alex", "Hana", "Luís", "Tariq", "Edda", "Mariam", "Drew", "Nico", "Rei"),
        ("Reykjavík", "Durban", "Halifax", "Dublin", "Nagoya", "Rotterdam", "Pune", "Recife"),
        (
            "Wednesday",
            "Friday",
            "January",
            "November",
            "this February",
            "2025",
            "Jan 18",
            "the winter update",
        ),
        ("joz_lab", "saniya_dev", "finch_two", "nando_xu", "aya_local", "taylor_p"),
    ),
}
TOPICS["reviewed"] = TOPICS["eval"]
CAST["reviewed"] = CAST["eval"]
TOPICS["eval"] = (
    ("tech", "the printer driver", "rasterization time", "a missing font", "the printer meetup"),
    (
        "tech",
        "the podcast player rollout",
        "buffering time",
        "Bluetooth handoff",
        "the developer stream",
    ),
    ("finance", "the parking levy", "net revenue", "weekend exemptions", "the finance committee"),
    ("finance", "the insurance renewal", "deductibles", "a flood exclusion", "the broker Q&A"),
    (
        "sports",
        "the doubles rotation",
        "first-serve percentage",
        "a late injury",
        "the warmup match",
    ),
    ("sports", "the draft lottery", "the draw order", "a forfeited pick", "the live draw"),
    (
        "news",
        "the bridge inspection",
        "repair costs",
        "a lane restriction",
        "the transport briefing",
    ),
    ("news", "the language program", "attendance", "a teacher shortage", "the school forum"),
    ("life", "the rental kiln", "firing time", "a stuck damper", "the ceramics class"),
    ("life", "the volunteer rota", "evening coverage", "a caretaker's shift", "the garden cleanup"),
)
CAST["eval"] = (
    ("Mara", "Nell", "Hiro", "Omar", "Kavya", "Diogo", "Priya", "Lin", "Marta", "Benoît"),
    ("Bergen", "Ghaziabad", "Córdoba", "Tunis", "Kobe", "Bend", "Graz", "Cork"),
    (
        "late May",
        "November 4",
        "Friday morning",
        "February",
        "last August",
        "2022",
        "the fall patch",
    ),
    ("tansydraws", "omar_repair", "sharpset", "anne_csv", "rose_rix", "chao_l"),
)
TOPICS["reviewed_latest"] = TOPICS["eval"]
CAST["reviewed_latest"] = CAST["eval"]
TOPICS["eval"] = (
    ("tech", "the patch release", "CPU wakeups", "a stale socket", "the release call"),
    ("tech", "the label printer", "characters per second", "a misaligned head", "the workshop"),
    ("tech", "the imaging update", "shutter delay", "low light", "the photo walk"),
    ("tech", "the compiler rollout", "peak memory", "a larger symbol table", "the build review"),
    (
        "finance",
        "the dividend notice",
        "payout per share",
        "a changed record date",
        "the investor call",
    ),
    (
        "finance",
        "the parking contract",
        "operating margin",
        "early repayment",
        "the budget meeting",
    ),
    (
        "finance",
        "the pension vote",
        "net contributions",
        "a higher age threshold",
        "the union session",
    ),
    ("finance", "the fare cap", "monthly spend", "a refund lag", "the finance Q&A"),
    ("sports", "the relay switch", "the lap split", "a missed handoff", "the athletics meet"),
    ("sports", "the scrimmage rules", "the injury count", "a smaller lineup", "the open practice"),
    ("sports", "the cup schedule", "rest days", "an extra flight", "the second leg"),
    ("sports", "the tiebreak change", "saves per game", "a late kickoff", "the youth final"),
    ("news", "the clinic move", "appointment length", "an elevator outage", "the town hall"),
    ("news", "the rail works", "arrival times", "a rerouted stop", "the station consultation"),
    ("news", "the ferry vote", "passenger counts", "an early cutoff", "the harbor meeting"),
    ("news", "the permit revision", "wait times", "a waiver", "the council vote"),
    ("life", "the gallery workshops", "attendance", "a studio repair", "the exhibition"),
    ("life", "the rehearsal app", "sync delay", "a missing chart", "the band practice"),
    ("life", "the ration list", "weekly orders", "a shift change", "the garden meetup"),
    ("life", "the camera club signup", "the age range", "a canceled class", "the photo show"),
)
CAST["eval"] = (
    ("Eli", "Layla", "Imogen", "Chika", "Amina", "Sven", "Vinh", "Emilio"),
    ("Richmond", "Sendai", "Porto", "Kenitra", "Cardiff", "Chennai", "Brno", "Salta"),
    ("Saturday", "late February", "last October", "June 18", "August 3", "2021", "the evening run"),
    ("airframei", "tess_45", "g_audit", "devnovak", "chikareads", "hello_vinh"),
)
LINK = re.compile(
    r"https?://|\bwww\.|\bt\.co/|\bt\.me/|\b(?:[a-z0-9-]+\.)*example\.com(?:\b|/)", re.IGNORECASE
)
SPACE = re.compile(r"\s+")


def canonical(text):
    return SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def sample_context(split, rng):
    domain, thing, measure, point, event = rng.choice(TOPICS[split])
    people, places, dates, handles = CAST[split]
    number, other, third = rng.sample(
        (2, 3, 4, 5, 7, 8, 11, 12, 15, 17, 19, 24, 31, 48, 72, 100), 3
    )
    slug = re.sub(r"[^a-z0-9]+", "-", thing.lower()).strip("-")
    return {
        "thing": thing,
        "measure": measure,
        "point": point,
        "event": event,
        "person": rng.choice(people),
        "place": rng.choice(places),
        "date": rng.choice(dates),
        "handle": rng.choice(handles),
        "number": number,
        "other": other,
        "third": third,
        "link": f"https://{domain}.example/{slug}",
    }


def metadata(text, is_reply, label, rng):
    # Use a shared mixture across all classes to keep text indispensable.
    age, popularity = rng.choice(((5, 2.3), (7, 3.7), (7, 5.9), (8, 7.8), (8, 10.1)))
    if label == "spam_bot" and rng.random() < 0.22:
        age -= 1.3
        popularity -= 0.6
    age_days = min(7300, max(1, round(math.exp(rng.gauss(age, 1.35)))))
    followers = max(0, round(math.exp(rng.gauss(popularity, 1.7))) - 1)
    following = min(20000, max(0, round(math.exp(rng.gauss(5 + popularity / 12, 1.47))) - 1))
    return {
        "is_reply": is_reply,
        "has_link": bool(LINK.search(text)),
        "account_age_days": age_days,
        "followers": followers,
        "following": following,
        "blue_verified": rng.random() < min(0.29, 0.03 + popularity / 62),
    }


def render(template, split, rng):
    context = sample_context(split, rng)
    text = template.format_map(context).replace(r"\n", "\n")
    text = re.sub(r"(?i)\b(the|my|our|your|this) the\b", r"\1", text)
    # Common unedited tweet phrasing: allow low casing except for deliberately
    # all-caps fragments and keep all text unprefixed most of the time.
    if rng.random() < 0.13 and not text.split(maxsplit=1)[0].isupper():
        text = text[0].lower() + text[1:]
    return text


def rows_for_label(split, label, target, seen, rng):
    family_text = FAMILIES[split][LABELS.index(label)]
    families = [line.split("|", 1) for line in family_text.splitlines() if line.strip()]
    pending = [
        (index, marker == "R", tuple(part.strip() for part in text.split("¦")))
        for index, (marker, text) in enumerate(families, start=1)
    ]
    rows = []
    while len(rows) < target and pending:
        rng.shuffle(pending)
        may_generate_more = []
        for index, is_reply, templates in pending:
            if len(rows) >= target:
                break
            for _ in range(120):
                text = render(rng.choice(templates), split, rng)
                key = canonical(text)
                if key in seen:
                    continue
                seen.add(key)
                source = f"programmatic:{split}:{label}:{index:02}"
                rows.append(
                    {
                        "text": text,
                        "label": label,
                        **metadata(text, is_reply, label, rng),
                        "source": source,
                    }
                )
                may_generate_more.append((index, is_reply, templates))
                break
        pending = may_generate_more
    if len(rows) != target:
        raise ValueError(f"{split}/{label}: wanted {target}, generated {len(rows)} unique examples")
    return rows


def load_provider(path, rows_by_split, seen, rng, *, eval_destination):
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        candidate = json.loads(line)
        text = candidate.get("text")
        label = candidate.get("label")
        split = candidate.get("split", "train")
        if (
            not isinstance(text, str)
            or not text.strip()
            or label not in LABELS
            or split not in ("train", "calibration", "eval")
        ):
            raise ValueError(f"{path}:{line_number}: expected text, class label, and valid split")
        if split == "eval":
            if eval_destination is None:
                continue
            split = eval_destination
        source = candidate.get("source", "provider")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{path}:{line_number}: source must be a non-empty string")
        text = text.strip()
        key = canonical(text)
        if key in seen:
            continue
        fields = metadata(text, rng.random() < 0.64, label, rng)
        for name, generated in fields.items():
            value = candidate.get(name, generated)
            if type(value) is not type(generated) or (type(value) is int and value < 0):
                raise ValueError(f"{path}:{line_number}: invalid {name}")
            fields[name] = value
        fields["has_link"] = bool(LINK.search(text)) or fields["has_link"]
        rows_by_split[split].append({"text": text, "label": label, **fields, "source": source})
        seen.add(key)


def unlabeled_rows(train, seen, rng, target=1500):
    groups = {label: [row for row in train if row["label"] == label] for label in LABELS}
    transforms = (
        lambda text: text.rstrip(".?!") + "…",
        lambda text: "btw " + text if len(text) < 250 else text,
        lambda text: text.replace("—", "–").replace("’", "'"),
        lambda text: text.replace("\n", " ").replace("  ", " "),
        lambda text: re.sub(r"\b[0-9]+\b", lambda match: str(int(match[0]) + 2), text, count=1),
        lambda text: text + rng.choice((" lol", " 👀", " rn", " idk")),
        lambda text: re.sub(r", (?=[a-z])", " — ", text, count=1),
    )
    augmented = []
    for index in range(target):
        pool = groups[LABELS[index % len(LABELS)]]
        for _ in range(250):
            parent = rng.choice(pool)
            text = rng.choice(transforms)(parent["text"])
            key = canonical(text)
            if key in seen:
                continue
            seen.add(key)
            row = {
                **parent,
                "text": text,
                "label": None,
                "source": f"augmentation:{parent['source']}",
            }
            augmented.append(row)
            break
        else:
            raise ValueError(f"Couldn't generate unlabeled example {index + 1}")
    return augmented


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(
    output_dir,
    provider_data=None,
    reviewed_provider_data=None,
    final_provider_data=None,
    qualification_provider_data=None,
    seed=1729,
):
    rng = random.Random(seed)
    seen = set()
    rows_by_split = {
        split: [
            row
            for label, target in zip(LABELS, targets, strict=True)
            for row in rows_for_label(split, label, target, seen, rng)
        ]
        for split, targets in COUNTS.items()
    }
    for reviewed in ("reviewed", "reviewed_latest"):
        rows_by_split["calibration"].extend(rows_by_split.pop(reviewed))
    for path, eval_destination in (
        (provider_data, None),
        (reviewed_provider_data, "calibration"),
        (final_provider_data, "calibration"),
        (qualification_provider_data, "eval"),
    ):
        if path is not None:
            load_provider(path, rows_by_split, seen, rng, eval_destination=eval_destination)
    rows_by_split["unlabeled"] = unlabeled_rows(rows_by_split["train"], seen, rng)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "splits": {}}
    for split, rows in rows_by_split.items():
        rng.shuffle(rows)
        digest = write_jsonl(output_dir / f"{split}.jsonl", rows)
        manifest["splits"][split] = {
            "rows": len(rows),
            "sha256": digest,
            "labels": dict(Counter(row["label"] or "unlabeled" for row in rows)),
            "programmatic_families": len(
                {row["source"] for row in rows if row["source"].startswith("programmatic:")}
            ),
            "provider_rows": sum(
                not row["source"].startswith(("programmatic:", "augmentation:")) for row in rows
            ),
        }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument(
        "--provider-data", type=Path, help="Optional Grok/Gemini JSONL. Defaults rows to train."
    )
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--reviewed-provider-data", type=Path, help="Optional previous holdout added to calibration"
    )
    parser.add_argument(
        "--final-provider-data",
        type=Path,
        help="Optional additional previous holdout and training rows",
    )
    parser.add_argument(
        "--qualification-provider-data",
        type=Path,
        help="Optional fresh provider rows for qualification",
    )
    args = parser.parse_args()
    manifest = generate(
        args.output_dir,
        args.provider_data,
        args.reviewed_provider_data,
        args.final_provider_data,
        args.qualification_provider_data,
        args.seed,
    )
    for split, metrics in manifest["splits"].items():
        print(f"{split}: {metrics['rows']} rows, {metrics['provider_rows']} from a provider")


if __name__ == "__main__":
    main()
