use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};
use unicode_segmentation::UnicodeSegmentation;

/// Casefold, apply NFKC, unify curly apostrophes, and drop diacritics so "Mökki" and
/// "mokki" compare equal and "Caroline’s" normalizes cleanly.
pub fn normalize(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let folded: String = s
        .nfkd()
        .filter(|c| !is_combining_mark(*c))
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{02bc}' => '\'',
            other => other,
        })
        .flat_map(char::to_lowercase)
        .collect();
    folded.nfkc().collect()
}

/// Strip trailing English possessive and contraction clitics (`'s`, `'d`, `'ll`, `'ve`,
/// `'re`, `'m`) left attached by UAX #29 `unicode_words()`.
fn strip_clitic(w: &str) -> &str {
    let w = w.trim_matches('\'');
    for suf in ["'s", "'d", "'m", "'ll", "'ve", "'re"] {
        if let Some(stem) = w.strip_suffix(suf) {
            if stem.len() >= 2 {
                return stem;
            }
        }
    }
    w
}

/// Normalized word tokens, split on Unicode word boundaries with possessives stripped.
pub fn words(s: &str) -> Vec<String> {
    normalize(s)
        .unicode_words()
        .map(strip_clitic)
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

// Small place associations for retrieval, never a geocoder. US sample
// derived from plotly/datasets/us-cities-top-1k.csv (see TRAINING.md).
pub(crate) const US_PLACES: &[(&str, &str)] = &[
    ("alabama", "birmingham|montgomery|mobile"),
    ("alaska", "anchorage"),
    ("arizona", "phoenix|tucson|mesa|chandler|gilbert|scottsdale|tempe|surprise"),
    ("arkansas", "little rock|fort smith"),
    ("california", "los angeles|san diego|san jose|san francisco|fresno|sacramento|long beach|oakland|bakersfield|anaheim|santa ana|riverside|stockton|chula vista|irvine|fremont|san bernardino|modesto|oxnard|fontana|moreno valley|huntington beach|santa clarita|garden grove|oceanside|santa rosa|rancho cucamonga|ontario|elk grove|corona|palmdale|salinas|hayward|pomona|escondido|sunnyvale|torrance|orange|fullerton|thousand oaks|visalia|simi valley|victorville|santa clara|vallejo|berkeley|el monte|downey|costa mesa|inglewood|carlsbad|west covina|murrieta|antioch|temecula|daly city|burbank|santa maria|el cajon|rialto|san mateo"),
    ("colorado", "denver|colorado springs|fort collins|thornton|arvada|pueblo|centennial|boulder"),
    ("connecticut", "bridgeport|new haven|stamford|hartford|waterbury"),
    ("delaware", "dover"),
    ("district of columbia", "washington"),
    ("florida", "miami|tampa|orlando|hialeah|tallahassee|fort lauderdale|cape coral|pembroke pines|hollywood|miramar|gainesville|coral springs|miami gardens|clearwater|palm bay|pompano beach|west palm beach|lakeland"),
    ("georgia", "atlanta|savannah"),
    ("hawaii", "honolulu"),
    ("idaho", "boise|nampa"),
    ("illinois", "chicago|rockford|joliet|naperville|elgin"),
    ("indiana", "indianapolis|fort wayne|evansville|south bend"),
    ("iowa", "des moines|cedar rapids|davenport"),
    ("kansas", "wichita|overland park|olathe|topeka"),
    ("kentucky", "louisville|bowling green"),
    ("louisiana", "new orleans|baton rouge|shreveport"),
    ("maine", "portland|augusta"),
    ("maryland", "baltimore|frederick"),
    ("massachusetts", "boston|worcester|lowell|cambridge"),
    ("michigan", "detroit|grand rapids|sterling heights|ann arbor|lansing"),
    ("minnesota", "minneapolis|duluth"),
    ("mississippi", "gulfport|southaven"),
    ("missouri", "kansas city|st louis|independence|blue springs"),
    ("montana", "billings|missoula"),
    ("nebraska", "omaha|grand island"),
    ("nevada", "las vegas|henderson|reno|north las vegas"),
    ("new hampshire", "manchester|nashua"),
    ("new jersey", "jersey city|paterson|elizabeth"),
    ("new mexico", "albuquerque|las cruces"),
    ("new york", "new york|buffalo|yonkers|syracuse"),
    ("north carolina", "charlotte|raleigh|greensboro|durham|cary|high point"),
    ("north dakota", "fargo|bismarck"),
    ("ohio", "columbus|cleveland|cincinnati|toledo|akron|dayton"),
    ("oklahoma", "oklahoma city|tulsa|norman|broken arrow"),
    ("oregon", "portland|eugene|gresham"),
    ("pennsylvania", "philadelphia|pittsburgh|allentown|erie"),
    ("rhode island", "providence|warwick"),
    ("south carolina", "north charleston|mount pleasant"),
    ("south dakota", "sioux falls|rapid city"),
    ("tennessee", "memphis|nashville|knoxville|chattanooga|clarksville|murfreesboro"),
    ("texas", "houston|san antonio|dallas|austin|fort worth|el paso|arlington|corpus christi|plano|laredo|lubbock|garland|irving|amarillo|grand prairie|brownsville|mckinney|mesquite|killeen|frisco|mcallen|waco|carrollton|denton|abilene|odessa|round rock|wichita falls|richardson|lewisville|tyler|pearland|college station"),
    ("utah", "salt lake city|west valley city|provo|west jordan"),
    ("vermont", "burlington|montpelier"),
    ("virginia", "virginia beach|norfolk|chesapeake|newport news|hampton"),
    ("washington", "seattle|spokane|tacoma|vancouver|kent"),
    ("west virginia", "huntington"),
    ("wisconsin", "milwaukee|green bay"),
    ("wyoming", "cheyenne|casper"),
];

pub(crate) const WORLD_PLACES: &[(&str, &str)] = &[
    ("argentina", "buenos aires"), ("australia", "sydney|melbourne|canberra|brisbane"),
    ("austria", "vienna|salzburg"), ("belgium", "brussels|antwerp"),
    ("brazil", "rio de janeiro|sao paulo"), ("canada", "montreal|toronto|vancouver|ottawa|calgary"),
    ("chile", "santiago"), ("china", "beijing|shanghai|shenzhen"),
    ("colombia", "bogota|medellin"), ("denmark", "copenhagen"), ("egypt", "cairo"),
    ("finland", "helsinki"), ("france", "paris|lyon|marseille"),
    ("germany", "berlin|munich|hamburg|frankfurt"), ("greece", "athens"),
    ("india", "mumbai|delhi|bangalore|chennai"), ("indonesia", "jakarta|bali"),
    ("ireland", "dublin"), ("italy", "rome|venice|florence|milan|naples"),
    ("japan", "tokyo|kyoto|osaka|hiroshima"), ("kenya", "nairobi"),
    ("mexico", "mexico city|cancun|guadalajara"), ("morocco", "marrakech|casablanca"),
    ("netherlands", "amsterdam|rotterdam"), ("new zealand", "auckland|wellington"),
    ("norway", "oslo|bergen"), ("peru", "lima|cusco"), ("philippines", "manila"),
    ("poland", "warsaw|krakow"), ("portugal", "lisbon|porto"),
    ("south africa", "johannesburg|cape town"), ("south korea", "seoul|busan"),
    ("spain", "barcelona|madrid|seville"), ("sweden", "stockholm|gothenburg"),
    ("switzerland", "zurich|geneva|bern"), ("thailand", "bangkok|phuket"),
    ("turkey", "istanbul|ankara"), ("united kingdom", "london|edinburgh|manchester|glasgow"),
    ("vietnam", "hanoi|ho chi minh city"),
];

// Directed concept expansions. A match suggests a source to inspect,
// without asserting equivalence between a category and its examples.
pub(crate) const CONCEPTS: &[(&str, &str)] = &[
    ("animal animals pets pet", "dog dogs cat cats puppy kitten bird rabbit turtle turtles hamster fish horse"),
    ("dog dogs", "pup pups puppy puppies canine rescue leash shelter"),
    ("cat cats", "kitten kittens feline tabby"),
    ("sports sport exercise workout fitness", "gym run running jog yoga cycling tennis basketball soccer swimming training"),
    ("outdoor outdoors", "hiking hike camping trail climbing fishing kayaking picnic cycling backpacking"),
    ("music musician", "piano guitar drums violin singing singer concert orchestra band album"),
    ("art creative artwork", "painting drawing sketch sculpture design photography writing dance"),
    ("movie movies cinema", "film films watched screening theater premiere director script"),
    ("books reading", "novel author library fiction memoir read"),
    ("food meals recipe recipes cooking", "baked cook cooking soup dinner lunch dish ingredients baking"),
    ("travel trip visited", "flew flight airport vacation abroad journey touring sightseeing"),
    ("career job profession occupation", "work working hired employer company office business training degree"),
    ("school study education", "class college university degree graduation student campus course"),
    ("volunteering volunteer charity", "donate donated donation shelter fundraising nonprofit community"),
    ("family relatives", "parents mom dad brother sister children kids son daughter spouse"),
    ("relationship married dating", "single spouse husband wife fiance boyfriend girlfriend partner wedding divorced"),
    ("friends friendship", "friend buddy buddies teammates teammate pals colleagues"),
    ("destress relax unwind stress", "escape relaxing calm peaceful meditation yoga break peace relief"),
    ("entrepreneur entrepreneurial startup", "business owner company store venture founder"),
    ("mental wellbeing", "therapy counseling anxiety depression support stress therapist"),
];

/// Joined forms of hyphenated alphabetic compounds (`"de-stress"` -> `"destress"`,
/// `"co-worker"` -> `"coworker"`, `"break-up"` -> `"breakup"`) so hyphenated and solid
/// spellings match symmetrically in lexical and token-level retrieval.
pub fn hyphen_compounds(s: &str) -> Vec<String> {
    if !s.contains('-') {
        return Vec::new();
    }
    let norm = normalize(s);
    let mut out = Vec::new();
    for raw in norm.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'') {
        let tok = strip_clitic(raw.trim_matches('-'));
        if !tok.contains('-') {
            continue;
        }
        let parts: Vec<&str> = tok.split('-').filter(|p| !p.is_empty()).collect();
        if (2..=3).contains(&parts.len())
            && parts.iter().all(|p| (2..=16).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_alphabetic()))
        {
            out.push(parts.concat());
        }
    }
    out
}

fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn has_vowel(b: &[u8]) -> bool {
    b.iter().copied().any(is_vowel)
}

/// Fast, deterministic pure-Rust morphological stemmer (Snowball/Porter-style) for ASCII
/// alphabetic words. Non-ASCII words and short words (`< 4` chars) are returned unchanged.
/// Used for dual BM25 indexing (`surface` + `~stem`) so inflections (`painted` ↔ `painting`,
/// `camped` ↔ `camping`, `events` ↔ `event`, `adoption` ↔ `adopt`, `agencies` ↔ `agency`)
/// match without sacrificing exact-token precision.
pub fn stem(w: &str) -> String {
    if !w.is_ascii() || w.len() < 4 || !w.bytes().all(|b| b.is_ascii_alphabetic()) {
        return w.to_string();
    }
    let mut s = w.to_string();

    // Step 1a: plurals (`ies`, `sses`, `s`).
    if s.ends_with("sses") {
        s.truncate(s.len() - 2);
    } else if s.ends_with("ies") && s.len() > 4 {
        s.truncate(s.len() - 3);
        s.push('i');
    } else if s.ends_with('s') && !s.ends_with("ss") && !s.ends_with("us") && !s.ends_with("is") && s.len() >= 4 {
        s.pop();
    }

    // Step 1b: `-eed`, `-ing`, `-ed` (only when the stem still contains a vowel).
    if s.ends_with("eed") {
        if s.len() > 4 {
            s.pop();
        }
    } else {
        let stripped = if s.ends_with("ing") && s.len() >= 5 && has_vowel(&s.as_bytes()[..s.len() - 3]) {
            s.truncate(s.len() - 3);
            true
        } else if s.ends_with("ed") && s.len() >= 4 && has_vowel(&s.as_bytes()[..s.len() - 2]) {
            s.truncate(s.len() - 2);
            true
        } else {
            false
        };
        if stripped {
            if s.ends_with("at") || s.ends_with("bl") || s.ends_with("iz") {
                s.push('e');
            } else if s.len() >= 3 {
                let b = s.as_bytes();
                let last = b[b.len() - 1];
                if last == b[b.len() - 2] && matches!(last, b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't') {
                    s.pop();
                }
            }
        }
    }

    // Step 2: common nominal/derivational suffixes (`-ational`, `-tional`, `-ation`, `-tion`, `-ment`, `-ness`).
    for (suf, rep, min_stem) in [
        ("ational", "at", 3usize),
        ("tional", "tion", 3),
        ("ation", "at", 3),
        ("ition", "it", 3),
        ("tion", "t", 3),
        ("ment", "", 4),
        ("ness", "", 4),
        ("ingly", "", 3),
        ("edly", "", 3),
    ] {
        if let Some(prefix) = s.strip_suffix(suf) {
            if prefix.len() >= min_stem && has_vowel(prefix.as_bytes()) {
                s = format!("{prefix}{rep}");
                break;
            }
        }
    }

    // Step 3: `-y` -> `-i` after a consonant (`agency` -> `agenci`, matching `agencies` -> `agenci`).
    if s.ends_with('y') && s.len() > 4 && !is_vowel(s.as_bytes()[s.len() - 2]) {
        s.pop();
        s.push('i');
    }

    // Step 4: drop trailing silent `-e` (`hike`/`hiked`/`hiking` -> `hik`, `participate`/`participated` -> `participat`).
    if s.ends_with('e') && s.len() >= 4 && has_vowel(&s.as_bytes()[..s.len() - 1]) && !s.ends_with("ee") {
        s.pop();
    }

    // Collapse double `l` at end (`counsel` vs `counsell`).
    if s.ends_with("ll") && s.len() > 4 {
        s.pop();
    }

    s
}

/// Split a note body into passages of roughly `target` bytes on paragraph and sentence
/// boundaries. Long notes are indexed passage by passage and scored by their best passage.
pub fn passages(body: &str, target: usize) -> Vec<String> {
    let body = body.replace("\r\n", "\n");
    let mut out = Vec::new();
    let mut cur = String::new();
    for para in body.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let pieces: Vec<&str> = if para.len() > target {
            para.unicode_sentences().collect()
        } else {
            vec![para]
        };
        for piece in pieces {
            let piece = piece.trim();
            if piece.is_empty() {
                continue;
            }
            if !cur.is_empty() && cur.len() + piece.len() + 1 > target {
                out.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push('\n');
            }
            cur.push_str(piece);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Allocation-free exact check for guarded Damerau-Levenshtein distance == 1 between two
/// ASCII strings with the same initial character (1 insertion, 1 deletion, 1 substitution,
/// or 1 adjacent transposition after index 0).
pub fn is_damerau_dist_1(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.is_empty() || bb.is_empty() || ab[0] != bb[0] || ab == bb || ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    if ab.len() == bb.len() {
        let Some(i) = ab.iter().zip(bb).position(|(x, y)| x != y) else { return false };
        if ab[i + 1..] == bb[i + 1..] {
            return true;
        }
        return i + 1 < ab.len() && ab[i] == bb[i + 1] && ab[i + 1] == bb[i] && ab[i + 2..] == bb[i + 2..];
    }
    let (short, long) = if ab.len() < bb.len() { (ab, bb) } else { (bb, ab) };
    let i = short.iter().zip(long).position(|(x, y)| x != y).unwrap_or(short.len());
    short[i..] == long[i + 1..]
}

/// First `max` characters of `s` on a char boundary, with an ellipsis when cut.
pub fn snippet(s: &str, max: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let mut out: String = flat.chars().take(max).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_folds_case_and_diacritics() {
        assert_eq!(normalize("Mökki ÉTÉ"), "mokki ete");
    }

    #[test]
    fn words_strips_possessives_and_contractions() {
        assert_eq!(words("Caroline's painting’s amazing, isn't it?"), vec!["caroline", "painting", "amazing", "isn't", "it"]);
        assert_eq!(hyphen_compounds("Running farther to de-stress with a co-worker!"), vec!["destress", "coworker"]);
    }

    #[test]
    fn stemmer_unifies_inflections() {
        assert_eq!(stem("painted"), stem("painting"));
        assert_eq!(stem("painted"), stem("paints"));
        assert_eq!(stem("camped"), stem("camping"));
        assert_eq!(stem("hikes"), stem("hiking"));
        assert_eq!(stem("hiked"), stem("hike"));
        assert_eq!(stem("adopt"), stem("adoption"));
        assert_eq!(stem("adopted"), stem("adopting"));
        assert_eq!(stem("agencies"), stem("agency"));
        assert_eq!(stem("activities"), stem("activity"));
        assert_eq!(stem("running"), stem("run"));
        assert_eq!(stem("swimming"), stem("swim"));
        assert_eq!(stem("events"), stem("event"));
    }

    #[test]
    fn passages_respect_target() {
        let body = "One.\n\nTwo two.\n\n".to_string() + &"Long sentence here. ".repeat(80);
        let parts = passages(&body, 200);
        assert!(parts.len() > 2);
        assert!(parts.iter().all(|p| p.len() <= 260));
    }

    #[test]
    fn damerau_dist_1_handles_all_four_edit_types() {
        assert!(is_damerau_dist_1("melnie", "melanie"));     // deletion
        assert!(is_damerau_dist_1("mirella", "mirela"));     // insertion
        assert!(is_damerau_dist_1("carolnie", "caroline"));  // transposition
        assert!(is_damerau_dist_1("melania", "melanie"));    // substitution
        assert!(!is_damerau_dist_1("melanie", "melanie"));   // distance 0
        assert!(!is_damerau_dist_1("carrot", "parrot"));     // tested at caller first-char gate, dist 1 here
        assert!(!is_damerau_dist_1("melnie", "caroline"));   // distance > 1
    }
}
