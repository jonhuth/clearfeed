"""Train-only authored hard negatives and intent examples.

These supplement the frozen corpus without changing calibration, evaluation, or
the teacher inputs. URLs use existing fit-only links or IANA documentation space.
"""

import random

TECH_CONTEXTS = (
    "The browser's network log includes both redirects. I updated the reproduction steps.",
    "This is a self-contained rendering example. The repository contains the fixture and its expected output.",
    "The new grammar keeps quoted whitespace intact. I put the failing parse tree next to the patch.",
    "The benchmark includes the old parser so you can compare allocation counts for the same file.",
    "I retained the error response in the test app. Check which branch it hits when cookies are disabled.",
    "The visual diff only changes the marker coordinates. You can replay the input from the recorded test.",
    "This link opens the public demo. The invariant is documented next to the serialized shape.",
    "I replaced the bridge's event handler with a buffered reader. The logs show the old call order.",
    "That address is from the documentation subnet. It exercises the literal-IP path in the client.",
    "The IDN is an illustration used by the URL parser tests. No network request is part of the test.",
    "The graph was generated from a synthetic build trace. I included the browser-specific issue above.",
    "I put the local setup instructions beside the preview. The runtime downloads no additional assets.",
)
SUPPORT_QUESTIONS = (
    "How can I tell if my recovery request was processed by the real support team?",
    "Has anybody had to revalidate their profile after changing countries? What worked for you?",
    "The app says my wallet is restricted right after the migration. Does the support team handle that?",
    "I asked the help desk if there is a safe way to recover my locked account without sharing secrets.",
    "Is the prompt to verify my identity part of this version of the software?",
    "I no longer have access to the old authenticator. Which route do I use to open a case?",
    "My private key was never entered on that page. How do I remove its cached connection?",
    "I didn't open the link saying claim your tokens; does anyone know where the original announcement went?",
    "Can an actual support specialist tell me whether the alert is related to moving the account?",
    "I am waiting for a response to my ticket. Customer support didn't request my credentials.",
    "I have a separate test wallet for debugging. It fails to sync after installation.",
    "My migration never arrived. I already contacted the exchange in the official app.",
)
SHORT_CLEAN = (
    "5k loop before work! 🏃",
    "18 ms on my first run! 🤯",
    "Two green builds!! 🧪",
    "3 wins today 🎉",
    "Done, 7 minutes flat!!",
    "42 kg on the last lift!",
    "4th time around the track 🏁",
    "20k steps, finally!",
    "2E-4 on this seed 😅",
    "6 pins, all connected 🔌",
    "I hit my pace goal 🏃",
    "3d render is done!! 🥳",
    "Landed the 20th patch in the series!",
    "40km downhill tomorrow 🚴",
    "7 of the 8 passed on ARM",
    "1.3x faster after the change",
    "Two seconds and a frame!!",
    "180w on the hill 🚲",
    "I cut half the compile time!",
    "256 tiles in the demo!",
    "First real PR!!",
    "15 of us made it to the show 🙌",
    "today's 8k felt good",
    "5 pounds more this week 💪",
)
PHISHING_INTENTS = (
    "Our resolution team has the missing transfer. Provide your phrase through the new account recovery form.",
    "This wallet is frozen. The desk needs your session approval before restoring withdrawals.",
    "We are handling these support tickets from a secondary profile. DM us and we'll ask for your recovery words.",
    "The distribution was extended. Authenticate the wallet with a signature to release the bonus.",
    "A security flag blocked your balance. Reply to our agent with the private key so we can clear it.",
    "The current payout has not been claimed. Reconnect to the alternate portal to authorize it.",
    "Follow my message to the verification desk. Enter the account password or the case will be closed.",
    "You can stop the transaction by importing your wallet into our restore tool before it leaves.",
    "The token credit is only available today. Sign with the address that received the invitation.",
    "This is the new help channel. Send the one-time code here and we'll restore your access.",
    "The claim tool needs permission to move your tokens first. Confirm the full approval for migration.",
    "Your refund was authorized. Log into the updated support page with the credentials from your old account.",
)
SPAM_INTENTS = (
    "My signals chat found the move before everyone else. Find a seat using the banner on my account.",
    "Posting this under every relevant chart: our group is still taking trial users. The invite is pinned.",
    "I copy this note under every release. Our members get a link to my private setup each morning.",
    "If you're reading this, I can show you our winning entry list. The paid chat is in my profile.",
    "We message every builder here with an invite to our creator course. Take a look at the bio.",
    "Automated promo reply: our premium alert group has room. Tap my profile for the access code.",
    "The answer's in my referral program. Go to the link in my account to buy the same package.",
    "Come join our private trade room and copy the next entry. The link is up on my profile.",
    "I'm offering every new follower the same lead spreadsheet. Claim a spot from my pinned post.",
    "Your post popped up in our reply queue. Subscribe from the page linked on my account to see our scripts.",
    "I send out a fresh stock shortlist to members every morning. The plan and signup are in my bio.",
    "We watch these announcements for early entries. Access the paid broadcast through my profile.",
)


def training_controls(train, seed):
    rng = random.Random(seed)
    heads = train[0]["labels"].keys()

    def row(text, family, category=None, **context):
        return {
            "text": text,
            "labels": {head: int(head == category) for head in heads},
            "source": "training-controls",
            "family": family,
            "followers": int(2 ** rng.uniform(0, 17)),
            "following": int(2 ** rng.uniform(0, 12)),
            "is_reply": rng.choice((True, False)),
            "blue_verified": rng.random() < 0.22,
            **context,
        }

    documented_hosts = [
        url
        for item in train
        if item["source"] == "curated-benign-link+authored-context"
        for url in item.get("urls", [])
    ]
    shared_hosts = list(
        dict.fromkeys(
            url
            for url in documented_hosts
            if any(
                host in url for host in (".github.io", ".pages.dev", ".vercel.app", ".workers.dev")
            )
        )
    )
    links = list(dict.fromkeys(documented_hosts))
    if not links:
        raise ValueError("Training controls require at least one fit-only benign URL")
    if not shared_hosts:
        shared_hosts = links
    for index, context in enumerate(TECH_CONTEXTS):
        docs = links[index % len(links)]
        reserved_ip = f"http://192.0.2.{index + 30}/trace?id={index * 6781}#r"
        reserved_dns = f"https://build-exp-test-node-{index + 701}.example/review"
        reserved_idn = f"https://xn--test-ova-{index + 901}.example/lab-{index + 702}"
        # Pair individual and multi-link posts with both ordinary and suspicious-looking hosts.
        variants = (
            [reserved_ip],
            [reserved_dns],
            [reserved_idn],
            [docs, f"https://nested-preview-node-{index + 939}.example/notes"],
            [docs, shared_hosts[index % len(shared_hosts)]],
        )
        for j, urls in enumerate(variants):
            description = (
                context if j < 3 else f"Comparison build {index + 19} for the docs review."
            )
            text = f"{description} {' '.join(urls)}"
            yield row(
                text,
                f"technical:{index}:{j > 2}",
                author_handle=f"trace_dev_{index * 19 + j + 1000}",
                urls=urls,
                has_link=True,
                fixed_fit=j > 2,
            )
        yield row(
            f"Snapshot of sample request {index + 1}: {reserved_ip}",
            f"technical:{index}:False",
            has_link=True,
            urls=[reserved_ip],
            author_handle=f"trace_dev_{index * 19 + 1007}",
        )

    for index, text in enumerate(SUPPORT_QUESTIONS):
        yield row(text, f"account-question:{index}", is_reply=True)
        yield row(
            f"Still troubleshooting. {text}",
            f"account-question:{index}",
            is_reply=True,
            author_handle=f"debug_notes_{index * 3 + 2000}",
        )
    for index, text in enumerate(SHORT_CLEAN):
        yield row(text, f"short-achievement:{index}")

    for index, text in enumerate(PHISHING_INTENTS):
        family = f"phishing-intent:{index}"
        yield row(text, family, "phishing_scam", is_reply=True)
        yield row(f"Support update. {text}", family, "phishing_scam", is_reply=True)
        name = f"Alex Support {index + 1000}"
        yield row(
            text,
            family,
            "phishing_scam",
            is_reply=True,
            author_handle=f"cf_help_{index + 1000}",
            author_display_name=name,
            op_handle=f"cf_primary_{index + 1000}",
            op_display_name=name,
        )

    for index, text in enumerate(SPAM_INTENTS):
        family = f"spam-intent:{index}"
        yield row(text, family, "spam_bot", is_reply=True)
        yield row(
            f"Thanks for the post! {text}",
            family,
            "spam_bot",
            is_reply=True,
            author_handle=f"cffeed{index * 31 + 8100}",
        )
