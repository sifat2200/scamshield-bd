from scamshield.features.indicators import IndicatorFeatures, explain_indicators, find_indicators
from scamshield.text.attacks import ATTACKS, attack_all
from scamshield.text.normalize import deobfuscate, normalize, script_tag
from scamshield.text.transliterate import bangla_to_banglish

ZW = chr(0x200B)
CYR_A = chr(0x0430)


def test_normalize_undoes_obfuscation():
    assert normalize("Your b1ka5h acc0unt is bl0cked!") == "your bikash account is blocked!"
    assert normalize("C" + CYR_A + "ll now") == "call now"
    assert normalize("P" + ZW + "I" + ZW + "N") == "pin"
    assert normalize("f r e e  g i f t") == "free gift"


def test_normalize_masks_private_data_the_same_way():
    # Different masking styles of different datasets end in the same placeholders.
    assert normalize("call 01712345678") == normalize("call 017123XXXXX") == "call xphonex"
    assert normalize("visit hxxp://bkash-verify[.]xyz/login") == "visit xurlx"
    assert normalize("join t.me/XXXXX") == "join xurlx"
    assert normalize("mail abc@gmail.com") == "mail xemailx"
    assert normalize("TrxID XXXXX") == "trxid xidx"
    assert normalize("৫০০ টাকা") == "xnumx টাকা"


def test_normalize_keeps_meaningful_tokens():
    assert "1xbet" in deobfuscate("Play 1xbet")  # not turned into "ixbet"
    assert normalize("") == ""
    assert normalize(None) == ""


def test_transliteration():
    assert bangla_to_banglish("টাকা পাঠান") == "taka pathan"
    assert bangla_to_banglish("বিকাশ") == "bikash"
    assert bangla_to_banglish("জরুরি") == "joruri"
    assert bangla_to_banglish("করুন") == "korun"
    assert bangla_to_banglish("৫০০ টাকা।") == "500 taka."
    assert bangla_to_banglish("Hello বিকাশ") == "Hello bikash"


def test_script_tag():
    assert script_tag("আপনার বিকাশ একাউন্ট") == "bangla"
    assert script_tag("Your account is blocked") == "english"
    assert script_tag("apnar account e taka pathan ekhoni") == "banglish"
    assert script_tag("আপনার bKash account") == "mixed"


def test_indicators_cover_three_writing_styles():
    for text in ("Send your bKash PIN now", "আপনার বিকাশ পিন দিন", "apnar bikash pin pathan"):
        found = find_indicators(text)
        assert found["mobile_wallet"] and found["otp_pin"], text
    assert "Contains a link" in explain_indicators("click bit.ly/abc")


def test_indicators_ignore_lookalike_words():
    for text, name in (
        ("আমার বন্ধু কাল আসবে", "account_threat"),          # friend, not "closed"
        ("জন্ম নিবন্ধন করুন", "account_threat"),            # registration
        ("Meet me at 5 o'clock", "account_threat"),
        ("আর কোনো উপায় নেই", "mobile_wallet"),             # "way", not Upay
        ("নগদ টাকা সাথে রাখুন", "mobile_wallet"),           # cash, not Nagad
        ("মার্কেটিং টিমের মিটিং, মারকেটিং", "mobile_wallet"),
        ("Please drink tap water", "mobile_wallet"),
        ("রাওয়ালপিন্ডিতে খেলা হবে", "otp_pin"),
        ("ডায়াবেটিস পরীক্ষা করুন", "gambling"),
        ("We learn English at school", "job_loan"),
        ("বার্সেলোনা জিতেছে", "job_loan"),
        ("তোমাকে ছাড়া যাব না", "discount"),                 # "without"
    ):
        assert not find_indicators(text)[name], (text, name)
    for text, name in (
        ("আপনার একাউন্ট বন্ধ হবে", "account_threat"),
        ("Your account is locked, unblock it now", "account_threat"),
        ("বিকাশ/নগদ/উপায় থেকে রিচার্জ করুন", "mobile_wallet"),
        ("উপায় অ্যাপ থেকে পাঠান", "mobile_wallet"),
        ("আপনার পিনটি দিন", "otp_pin"),
        ("অনলাইন বেটিং ও বাজি", "gambling"),
        ("Earn from home", "job_loan"),
        ("বিশেষ মূল্যছাড়", "discount"),
    ):
        assert find_indicators(text)[name], (text, name)


def test_greeting_alone_is_not_shown_as_a_prize_offer():
    prize = "Mentions a prize, lottery or reward"
    for text in ("Congratulations on your new job!", "অভিনন্দন স্যার", "Obhinondon apu"):
        assert prize not in explain_indicators(text), text
    for text in ("Congratulations! You won 50000 taka", "অভিনন্দন! আপনি লটারি জিতেছেন"):
        assert prize in explain_indicators(text), text


def test_fee_demand_needs_a_request_to_pay():
    for text in ["Pay the delivery fee now", "An unpaid import duty must be cleared",
                 "Please send 500 tk processing charge", "Apnar delivery charge baki, ekhoni pathan",
                 "ডেলিভারি চার্জ ৫০ টাকা পাঠান",
                 "A customs charge is pending on your parcel", "Held until the handling fee is paid", "পার্সেল ছাড়াতে ফি দিন", "শুল্ক পরিশোধ করুন"]:
        assert find_indicators(text)["fee_demand"], text
    for text in ["Send Money Tk 1,000.00 successful, fee Tk 5.00", "No processing fee on new loans",
                 "You do not need to pay any fee", "Send it to the officer in charge",
                 "Phone e charge nai", "মোবাইলে চার্জ দিতে ভুলো না", "অফিস থেকে ফিরে টাকা দিব",
                 "ক্যাশ আউট সফল। চার্জ ৯.২৫ টাকা", "ডায়াল করুন, চার্জ ২.৬৭ টাকা/দিন",
                 "ট্যাক্স সহ রেট, মেয়াদ ৭দিন"]:
        assert not find_indicators(text)["fee_demand"], text


def test_indicator_features_ignore_obfuscation():
    # Length and script shares must come from the cleaned text, like the keyword flags.
    text = "Your bKash account is blocked! আপনার পিন দিন, pay 500 tk at http://bkash.xyz now"
    features = IndicatorFeatures().fit([text])
    clean = features.transform([text]).toarray()
    for name in ("homoglyph", "zero_width", "defanged_links", "spaced_letters", "bangla_digits"):
        attacked = attack_all([text], name, p=1.0, seed=1)[0]
        assert attacked != text, name
        assert (features.transform([attacked]).toarray() == clean).all(), name


def test_attacks_change_text_and_normalization_undoes_most():
    text = "Your bKash account is blocked, send PIN at http://bkash.xyz now"
    for name in ATTACKS:
        attacked = attack_all([text], name, p=1.0, seed=1)[0]
        assert isinstance(attacked, str) and attacked
    for name in ("homoglyph", "zero_width", "defanged_links", "spaced_letters"):
        attacked = attack_all([text], name, p=1.0, seed=1)[0]
        assert normalize(attacked) == normalize(text), name
