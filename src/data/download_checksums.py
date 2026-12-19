# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""SHA-256 checksums of raw files for datasets that download many files.

Each dict maps a file's path in the source project to the checksum published by
the host. Only files the loaders read are listed.
"""

# https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/SHA256SUMS.txt
BIG_IDEAS_SHA256: dict[str, str] = {
    "001/Dexcom_001.csv": "6333b21185f23834ab929e5d8bf9045bbed6268cdfd5030adab3c7d5ef689ef5",
    "001/Food_Log_001.csv": "f3811306821427602c43a1a99d1b215d8dd1a1bce9edc627b33360975b2bcace",
    "002/Dexcom_002.csv": "16a0112fa293a1be19b6cd45743faad5ec978eb36fd277781b1cbd6b8d0bf358",
    "002/Food_Log_002.csv": "673252f1a77a316256deb34dd6d2d0f9c54456478b01c6c40a88454450e0574f",
    "003/Dexcom_003.csv": "d0cb046839157b4a1823505b99823c2f2535d1c1a080b8aad3a05883800bcf37",
    "003/Food_Log_003.csv": "d89418cf006171b7761fa101a560a24dfb59f9937229178ea562a85f563dd4a5",
    "004/Dexcom_004.csv": "c0dc4ee5f8b3501a18d91ee6b117a518cf9bd1332f49a4281bd69e5ac841e927",
    "004/Food_Log_004.csv": "0a8d3dd6041b4dbe171ccaab769a4e3a20d25fa7ab6d7235c59b71ad1f9be2b3",
    "005/Dexcom_005.csv": "ae6762720b52b3a179d1a8d308e8568fea4a832b199111ca3a2b57bad4da109a",
    "005/Food_Log_005.csv": "d41a3beb0cc6639181fd15222dc1c7797d3660aa4b4566391c5aa4acad71e20a",
    "006/Dexcom_006.csv": "be7742cfa6755e6a200056497bae930c8a0b52f467184d1ce14ecbc4b66dd806",
    "006/Food_Log_006.csv": "cd08fbda74c5148321a30fc502c390ecb527596532fe5570aa9ce2a66abddf49",
    "007/Dexcom_007.csv": "c8488406134a6eefcb944058e8fb256e0d4db669920f129708e039250f7caf6b",
    "007/Food_Log_007.csv": "87788bc0f57c4846c79fe5cf4ae3de7e7709ce77fbf52148740d4cf9afb8a06b",
    "008/Dexcom_008.csv": "d188eec4a740f5f5cfdccfeceeaadb78da983f83cede2872dc3de5a6b1e05104",
    "008/Food_Log_008.csv": "19c0216229882277552da020dd17d34304887dd584a4dcd78169a0b160c4f0e9",
    "009/Dexcom_009.csv": "2609121bf35dce40477fe710ef9bc5a656276ed4624b44e821dca51d08e0487e",
    "009/Food_Log_009.csv": "c29d915f4766c8671bdda5b67fcfeaf6d2c35cdb6090db53c48dedbf118083c7",
    "010/Dexcom_010.csv": "7b0d819632b9d8def7b22a10fb03829d7bb2648eaed464b6884697e7b1cdfc87",
    "010/Food_Log_010.csv": "94550e0dc01da18a456a1e20be3849cd028cc4dac175dd54ac1cc7713c551293",
    "011/Dexcom_011.csv": "6cb15f7def679c0a526f32939fd07bef9458059938c2c169b0a5587e450f71c5",
    "011/Food_Log_011.csv": "317ec2b43ee49caa577ecc1bfcc2020d5ea9a8064db32e8b18bee051f04e8740",
    "012/Dexcom_012.csv": "00b9a16f43eaf62118c15b23e751b34c844e8a9da0416480dde4af1c65fafa8b",
    "012/Food_Log_012.csv": "256fe18faad6859fd23c4fbd9757e49bc901aba7ca1cdad4d14fd752cc64b501",
    "013/Dexcom_013.csv": "bed694aee354620e5d6c8e598dd81e37d5eca49b598d0d35e44dc45cff066ee9",
    "013/Food_Log_013.csv": "1ece2576c0ff97888e786f5fde70f1f36b3303525eeb36d5e43d0a6800ad9491",
    "014/Dexcom_014.csv": "92cc01a2322b6a9b98846e30ee1eb9493a7567be938696bc705293ac9fc90f90",
    "014/Food_Log_014.csv": "04953f851dfa0adfd7f57a6afbacd3113d9026d6b43aeb89b0707f3afef99dc5",
    "015/Dexcom_015.csv": "a7023af9bae77133292c4a6123ec35cb8a97f58fc8b8a44c89b0850095960456",
    "015/Food_Log_015.csv": "36b28e31374f6817eb6c6148920f654b23fd322e61041a4a700a19b6840f0d7f",
    "016/Dexcom_016.csv": "79e5861107b3fd010694268bcd564ea9af5f434d0eda3c890495ff2e504851dc",
    "016/Food_Log_016.csv": "1f197b2ee4a18b280d6b25422595a71772ae30be6841f6d69eae7bdb0a0af7c0",
    "Demographics.csv": "995ece21fd29be689c67aee8fd22659dea6755a28c4f84e07c28605fef80b9ac",
}
