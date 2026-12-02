# Text Preprocessing Functions

from nltk.data import find as nltk_data_find
from nltk.tokenize import word_tokenize
# required by word_tokenize: Punkt Tokenizer Models (punkt)
from nltk.tokenize import wordpunct_tokenize
from nltk.corpus import stopwords
# required by stopwords: stopwords corpora
from nltk.stem.porter import PorterStemmer
from nltk.stem import SnowballStemmer
import regex as re
import emoji

# The NLTK resources 'punkt' and 'stopwords' are required by the functions
# `get_terms` but are not installed by default.
# Please run the following to download it :
# > python -m nltk.downloader punkt stopwords

# Function removed because not used: extract_urls, unshorten_url and get_expanded_urls
# Now in this file: "C:\Users\Sophie\Dropbox\MesDossiers\ProjetDoctorat\CodePython\ResultsDuringCodeDevelopment\
#                    Refactoring\RemovedFilesAndFunctions\removed_functions.py"

#################################################################

# Regex used more than once

regex_url = r"""
    http[s]?://(?:[A-Za-z0-9-._~:/?#\[\]@!$&\'()*+,;=`.]|(?:\u2026|\.\.\.)|(?:%[0-9a-fA-F]{2}))+
    |                             # or truncation in http[s]?://
    http[s]?:/(?:\u2026|\.\.\.)
    |
    http[s]?:(?:\u2026|\.\.\.)
    |
    http[s]?(?:\u2026|\.\.\.)
    |
    htt(?:\u2026|\.\.\.)
    """
# References:
# https://marcobonzanini.com/2015/03/09/mining-twitter-data-with-python-part-2/
# https://stackoverflow.com/questions/1547899/which-characters-make-a-url-invalid
# with modification to accept truncation 

regex_emoticon = r"""
    (?:
      [<>]?
      [:;=8]                     # eyes
      [\-o\*\']?                 # optional nose
      [\)\]\(\[dDpP/\:\}\{@\|\\] # mouth
      |
      [\)\]\(\[dDpP/\:\}\{@\|\\] # mouth
      [\-o\*\']?                 # optional nose
      [:;=8]                     # eyes
      [<>]?
      |
      <3                         # heart
    )"""
# http://www.nltk.org/_modules/nltk/tokenize/casual.html

regex_emoji = "|".join(re.escape(p) for p in map(lambda x: "".join(x.split()), emoji.EMOJI_DATA.keys()))
# Source: https://stackoverflow.com/questions/43146528/how-to-extract-all-the-emojis-from-text

regex_youtube = r"^\s*(I liked a @YouTube video)( from [^\s]+)?\s*|^\s*(I added a video to a @YouTube playlist)\s*"


def get_regex_punctuation(exception):
    return r"[^\P{P}" + exception + r"]|[\u2000-\u206f]|[\u2e00-\u2e7f]|[\u3000-\u303f]"
# References for removing punctuation marks, with exceptions
# https://stackoverflow.com/questions/11066400/remove-punctuation-from-unicode-formatted-strings
# https://stackoverflow.com/questions/21209024/python-regex-remove-all-punctuation-except-hyphen-for-unicode-string
# https://stackoverflow.com/questions/3835917/how-do-i-specify-a-range-of-unicode-characters
# https://www.compart.com/en/unicode/category
# https://www.compart.com/en/unicode/block
# http://www.fileformat.info/info/unicode/category/index.htm


#################################################################


def remove_rt_youtube_intro(text):
    """
    Function to remove RT and YouTube information from the beginning of a group text

    RT info are removed as long as some are found at the beginning of text.

    :param text: text of a single group of reposts
    :type text: str

    :return: text without RT or YouTube information at the beginning, if any
    :rtype: str
    """

    # **RT classic case**
    #     if the text begins with r"^\s*RT(\s+[^:\s]*)?\s*:\s*", then remove that part;
    #     (begins with 0 or more whitespaces, than RT;
    #     possibly followed by at least one whitespace, then 0 or more characters which are not ":" or a whitespace;
    #     and finally 0 or more whitespaces, than ":", possibly followed by any number of whitespaces)
    #
    # **RT specific special cases**
    #     1. if the text begins with r"^RT {2}" (2 spaces after RT), then remove r"^RT  [^:]*:\s*";
    #     (begins with RT, followed by two spaces "  ", then 0 or more characters which are not ":",
    #     and finally ":", possibly followed by any number of whitespaces)
    #     In that case, there is typically more than 1 word between RT and ":".
    #
    #     2. if the text begins with r"^Retweeted(\s+[^:@]*)?\s@[^:@\s]+:\s*", then remove that part;
    #     (begins with Retweeted;
    #     possibly followed by at least one whitespace, then 0 or more characters which are not ":" nor "@";
    #     then a whitespace followed by @ and 1 or more characters which are not ":", "@" or a whitespace;
    #     and finally ":", possibly followed by any number of whitespaces)
    #
    #     3. if the text begins with r"^\s*RT(\s+[^\"\s]*)?\s*\"\s*", then remove that part.;
    #     (begins with 0 or more whitespaces, than RT;
    #     possibly followed by at least one whitespace, then 0 or more characters which are not '"' or a whitespace;
    #     and finally '"', possibly followed by any number of whitespaces)

    exp_rt_classic = re.compile(r"^\s*RT(\s+[^:\s]*)?\s*:\s*", re.IGNORECASE)
    exp_rt_case1 = re.compile(r"^RT {2}[^:]*:\s*", re.IGNORECASE)
    exp_rt_case2 = re.compile(r"^Retweeted(\s+[^:@]*)?@[^:@\s]+:\s*", re.IGNORECASE)
    exp_rt_case3 = re.compile(r"^\s*RT(\s+[^\"\s]*)?\s*\"\s*", re.IGNORECASE)
    
    keep_looping = True
    while keep_looping:
        result_classic = exp_rt_classic.search(text)
        result_case1 = exp_rt_case1.search(text)
        result_case2 = exp_rt_case2.search(text)
        result_case3 = exp_rt_case3.search(text)
        if result_classic:
            text = text[result_classic.end():]
        elif result_case1:
            text = text[result_case1.end():]
        elif result_case2:
            text = text[result_case2.end():]
        elif result_case3:
            text = text[result_case3.end():]
        else:
            keep_looping = False

    # YouTube info
    exp_youtube = re.compile(regex_youtube, re.IGNORECASE)
    result_youtube = exp_youtube.search(text)
    if result_youtube:
        text = text[result_youtube.end():]

    return text


def split_post(text):
    """
    Function to split a post's text into substrings

    Separators:
        - an URL (not kept);
        - ": " (space after important, otherwise potential emoticons split);
        - "-" (or "\u2013" = english dash, "\u2014" = em dash, "\u2015" = horizontal bar)
              with a space before or after (or both);
        - "|" with a space before or after (or both);
        - ">>" or "\u00bb";
        - a tabulation ("\t" or "\v") or a line return ("\n", "\r" or "\f");
        - "\"" if the text begins or ends with "\"", or contains r"\"[\n\r]".

    The following type of substrings are dropped,
    because they are unhelpful for the task of identifying groups constrained to be together
    or for the clustering based on text:
        - substrings with only repost information for sure;
        - substrings with only YouTube information for sure.

   It is possible to find those even after the first step, because
   RT and YouTube info are removed during that step only when present at the beginning of the text.

    :param text: text of a single group of reposts
    :type text: str

    :return: text substrings
    :rtype: list[str]
    """
    
    regex_sep = regex_url + r"|:\s|\s[-\u2013\u2014\u2015]|[-\u2013\u2014\u2015]\s|\s\||\|\s|>>|\u00bb|[\t\r\n\v\f]"
    # if text ends with r"\"\s*$", I add '"' in the list of separators
    if re.compile(r"\"\s*$").search(text):
        regex_sep += r"|\""
    exp_sep = re.compile(regex_sep, re.VERBOSE)
    exp_rt_only = re.compile(r"^\s*RT\s+[^:\s]*\s*$", re.IGNORECASE)
    #  (begins with 0 or more whitespaces, than RT, 0 or more whitespaces;
    #  then 0 or more characters which are not ":" or a whitespace;
    #  and finally 0 or more whitespaces, than ends)
    exp_youtube_only = re.compile(regex_youtube + r"$", re.IGNORECASE)
    
    # Splitting
    text_split = exp_sep.split(text)
    # Keeping only relevant substrings (length not null and not only RT or YouTube info)
    substrings = []
    for substring in text_split:
        if substring is not None:
            if len(substring) > 0:
                if (exp_rt_only.search(substring) is None) and (exp_youtube_only.search(substring) is None):
                    substrings.append(substring)
    
    return substrings


def identify_representative_substrings(substrings):
    """
    Function to identify a group's representative text substring(s),
    which are used to identify groups constrained to be together.

    Representative text substrings must:

    - be at least 15 characters long;
    - contain at least 4 words (normalized substring containing
      at least three spaces, because whitespaces have been adjusted);
    - not begin with "rt" and contain 0 or 1 space
      (previously uncaught RT info);
    - not contain "youtube" and "video" or "via youtube"
      (previously uncaught YouTube info).

    Substrings that do not have these characteristics are replaced by a 0 length strings.

    :param substrings: substrings from the text of a single group of reposts
                     (must have been previously normalized with normalize_text_preliminarily)
    :type substrings: list[str]

    :return: representative text substring(s) (possibly empty)
    :rtype: list[str]
    """

    min_nbr_char = 15
    min_nbr_words = 4
    exp_youtube_presence = re.compile(r"^(?=.*youtube)(?=.*video).*$|via youtube")

    # Identifying the text(s) to compare
    representative_substrings = []
    for substring in substrings:
        representative_substring = ""  # length 0 string if substring dropped
        if len(substring) >= min_nbr_char:
            nbr_spaces = substring.count(" ")
            if nbr_spaces + 1 >= min_nbr_words:
                if not (substring[:2] == "rt" and nbr_spaces in {0, 1}):
                    if exp_youtube_presence.search(substring) is None:
                        representative_substring = substring
        representative_substrings.append(representative_substring)

    return representative_substrings


def normalize_text_preliminarily(text):
    """
    Function for preliminary text normalization

    - removes emoticons, emojis and HTML tags (which are often emojis)
      (to do before other steps, because emoticons and HTML tags
      often contain punctuation marks);
    - removes punctuation marks (see regex_punctuation)
      (underscore '_' not included because it is accepted in user handle on X, formerly Twitter);
    - transforms to lowercase;
    - adjusts whitespaces (removing leading and trailing whitespaces,
      replacing sequences of whitespaces by a single space).

    :param text: text of a single group of reposts
    :type text: str

    :return: normalized text
    :rtype: str
    """

    exp_step1 = re.compile(regex_emoticon + "|" + regex_emoji + r"|<[^>]+>", re.VERBOSE)

    # Replacing emoticons and HTML tags by a single space
    text = exp_step1.sub(" ", text)
    # Replacing punctuation marks by a single space (except '_' because it is accepted in user handle on X, formerly Twitter)
    text = re.sub(get_regex_punctuation(exception="_"), " ", text)
    # Lower cases
    text = text.lower()
    # Removing leading and trailing whitespaces
    text = text.strip()
    # Removing duplicated whitespaces
    text = " ".join(text.split())

    return text


def recombine_substrings(substrings):
    """
    Function to recombine substrings, but dropping RT only substrings uncaught before

    :param substrings: substrings from a text of a single group of reposts
    :type substrings: list[str]

    :return: concatenated substrings (but dropping RT only substrings)
    :rtype: str
    """
    
    kept_substrings = []
    for substring in substrings:
        # normalization just to help RT only substrings detection
        normalized_substring = normalize_text_preliminarily(substring)
        if not (normalized_substring[:2] == "rt" and normalized_substring.count(" ") in {0, 1}):
            # Substring kept only if not only RT info
            kept_substrings.append(substring)  # substrings returned are not normalized

    return " ".join(kept_substrings)


def prepare_for_tokenization(text):
    """
    Function to preprocess text before tokenization

    - removes truncated words ("\u2026" and preceding non punctuation or whitespace characters, if any),
    - replaces emoticons by label " emoticon ",
    - adds spaces around recognized emojis,
    - transforms to lower case.

    :param text: text of a single group of reposts
    :type text: str

    :return: processed text
    :rtype: str
    """
    
    # removing truncated words
    exp_trunc = re.compile(r"\w*\u2026", re.UNICODE)
    text = exp_trunc.sub(u"", text)
        
    # replacing emoticons
    exp_emoticon = re.compile(r"\s" + regex_emoticon + r"($|\W)", re.VERBOSE | re.UNICODE)
    text = exp_emoticon.sub(u" emoticon ", text)

    # adding spaces around recognized emojis (second form = HTML tags)
    exp_emoji = re.compile(regex_emoji + r"|<f0><U\+\w\w\w\w><U\+\w\w\w\w><U\+\w\w\w\w>", re.IGNORECASE | re.UNICODE)
    text = exp_emoji.sub(r" \g<0> ", text)
    # The backreference \g<0> substitutes in the entire substring matched by the RE.
    # Source: https://docs.python.org/3.6/library/re.html#re.sub

    # transforming to lower cases
    text = text.lower()
    
    return text


def remove_punct_from_tokens(tokens):
    """
    Function to remove punctuation marks from tokens obtained with nltk function word_tokenize

    :param tokens: tokens from the text of a single group of repost
    :type tokens: list[str]

    :return: punctuation free tokens
    :rtype: list[str]
    """

    exp_dots = re.compile(r"(^|(?<=[a-z]))(\.)+((?=[a-z])|$)", re.IGNORECASE)
    tokens_no_punct = []
    for token in tokens:
        # Checking if token contains numbers
        # https://stackoverflow.com/questions/19859282/check-if-a-string-contains-a-number
        if any(char.isdigit() for char in token):
            # If so, punctuation is removed only at beginning
            token = re.sub("(" + get_regex_punctuation(exception="") + ")+$", "", token)
            # or end of string
            token = re.sub("^(" + get_regex_punctuation(exception="") + ")+", "", token)
            tokens_no_punct.append(token)
        else:
            # Otherwise:
            # Splitting token at punctuation marks, except "." and "/" for now
            split_token = re.split(get_regex_punctuation(exception="./"), token)
            for sub_token in split_token:
                if len(sub_token) > 0:
                    # Dropping "." preceded by a letter (or start of string) and followed by a letter (or end of string)
                    sub_token = exp_dots.sub("", sub_token)
                    # Splitting token at "/" if not 2 or 3 characters long
                    if len(sub_token) not in [0, 2, 3]:
                        split_sub_token = sub_token.split("/")
                    else:
                        split_sub_token = [sub_token]
                    for sub_sub_token in split_sub_token:
                        if len(sub_sub_token) > 0:
                            tokens_no_punct.append(sub_sub_token)

    return tokens_no_punct


def get_substrings(text):
    """
    Function to get substrings from the text of a group of reposts

    :param text: text of a single group of reposts
    :type text: str

    :return: substrings
    :rtype: list[str]
    """
    
    # Removing repost information
    text_no_rt = remove_rt_youtube_intro(text)
    
    # Splitting texts in substrings
    substrings = split_post(text_no_rt)

    return substrings


def get_representative_substrings(substrings):
    """
    Function to get representative substrings from text substrings of a group of reposts,
    which will be used to identify groups of reposts constrained to be together

    :param substrings: substrings from a text of a single group of reposts
    :type substrings: list[str]

    :return: representative substrings
    :rtype: list[str]
    """

    # Text normalization
    preprocessed_substrings = []
    for substring in substrings:
        preprocessed_substrings.append(normalize_text_preliminarily(substring))
    
    # Identification of representative substrings
    substrings = identify_representative_substrings(preprocessed_substrings)
    
    return substrings


def get_terms(substrings, language):
    """
    Function to get textTerms from text substrings of a group of reposts,
    which will be used for dissimilarity calculation

    :param substrings: substrings from a text of a single group of reposts
    :type substrings: list[str]
    :param language: language used in the substrings, as extracted from the dataset
    :type language: str

    :return: terms
    :rtype: list[str]
    """
    
    # Some preprocessing before tokenization:
    # dealing with truncated words, emoticons, emojis + lower cases
    # performed on recombined substrings, i.e. text without repost information (when detected), YouTube intro and urls
    cleaned_text = prepare_for_tokenization(recombine_substrings(substrings))

    # Tokenization
    # Error raised if NLTK resource 'punkt' is not installed
    try:
        nltk_data_find("tokenizers/punkt")
    except LookupError as e:
        raise RuntimeError(
            "Required NLTK resource 'punkt' is missing. "
            "Please run the following to download it: python -m nltk.downloader punkt"
        ) from e
    # word_tokenize tokenizes a string to split off punctuation other than periods
    try:
        tokens = word_tokenize(cleaned_text, language=language)
    except LookupError:
        tokens = wordpunct_tokenize(cleaned_text)

    # Punctuation marks removal
    terms = remove_punct_from_tokens(tokens)

    # Stopwords removal if available in NLTK for given language
    # Error raised if NLTK resource 'stopwords' is not installed
    try:
        nltk_data_find("corpora/stopwords")
    except LookupError as e:
        raise RuntimeError(
            "Required NLTK resource 'stopwords' is missing. "
            "Please run the following to download it: python -m nltk.downloader stopwords"
        ) from e
    if language in stopwords.fileids():
        my_stopwords = stopwords.words(language)
        if language == "english":
            # includes "s" (possessive form and = "is"), "m" (= "am"), "re" (= "are" or "were"),
            # "ve" (= "have") and "ll" (= "will") -> "'" should be removed before
            # but the tokenizer used creates "n't" (= "not") -> added to the list
            my_stopwords.extend(["n't"])
        terms = [term for term in terms if term not in set(my_stopwords)]
    # no stopwords removed if language not supported by NLTK

    # Stemming if available in NLTK for given language
    if language == "english":
        porter_stemmer = PorterStemmer()
        terms = [porter_stemmer.stem(word) for word in terms]
    else:
        if language in SnowballStemmer.languages:
            snowball_stemmer = SnowballStemmer(language)
            terms = [snowball_stemmer.stem(word) for word in terms]
    # no stemming performed if language not supported by NLTK

    return terms
