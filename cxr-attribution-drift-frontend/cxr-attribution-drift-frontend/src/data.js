export const project = {
  title: "Cross-Architecture Explainability-Drift Detection",
  shortTitle: "CXR Drift Lab",
  dataset: "NIH ChestX-ray14",
  cohort: 3874,
  train: 2710,
  validation: 580,
  test: 584,
  ap: 1937,
  pa: 1937,
  architectures: ["Swin Transformer Tiny", "XCiT Small"],
  externalValidation: "Pending",
};

export const classification = [
  { model: "Swin Tiny", auroc: 0.7235408670, auprc: 0.5577552391, accuracy: 0.7465753425, f1: 0.4861111111, sensitivity: 0.4069767442, specificity: 0.8883495146, tn: 366, fp: 46, fn: 102, tp: 70 },
  { model: "XCiT Small", auroc: 0.6954871303, auprc: 0.5127596353, accuracy: 0.7448630137, f1: 0.4697508897, sensitivity: 0.3837209302, specificity: 0.8956310670, tn: 369, fp: 43, fn: 106, tp: 66 },
];

export const drift = [
  { model: "Swin", split: "Validation", space: "Embedding", mmd: 0.06281678546, p: 0.001, auc: 0.9742766548, acc: 0.9206896552, std: null },
  { model: "Swin", split: "Validation", space: "Output probability", mmd: 0.0131961774, p: 0.020, auc: 0.5510635487, acc: 0.5500000000, std: null },
  { model: "Swin", split: "Validation", space: "Attribution", mmd: 0.01004046157, p: 0.004, auc: 0.6083234245, acc: 0.5804597700, std: null },
  { model: "XCiT", split: "Validation", space: "Embedding", mmd: 0.0671564991, p: 0.001, auc: 0.9815431365, acc: 0.9339080460, std: null },
  { model: "XCiT", split: "Validation", space: "Output probability", mmd: 0.0374395803, p: 0.001, auc: 0.6259743691, acc: 0.5896551724, std: null },
  { model: "XCiT", split: "Validation", space: "Attribution", mmd: 0.01375989532, p: 0.003, auc: 0.7180869335, acc: 0.6689655172, std: null },
  { model: "Swin", split: "Test", space: "Embedding", mmd: 0.06829601903, p: 0.001, auc: 0.9826058884, acc: 0.9448863636, std: 0.0087518358 },
  { model: "Swin", split: "Test", space: "Output probability", mmd: 0.02621620101, p: 0.001, auc: 0.5723140496, acc: 0.5693181818, std: 0.0320512800 },
  { model: "Swin", split: "Test", space: "Attribution", mmd: 0.01462593159, p: 0.001, auc: 0.6502970041, acc: 0.6045454545, std: 0.0402499365 },
  { model: "XCiT", split: "Test", space: "Embedding", mmd: 0.07033323272, p: 0.001, auc: 0.9714876033, acc: 0.9159090909, std: 0.0089661546 },
  { model: "XCiT", split: "Test", space: "Output probability", mmd: 0.07051659948, p: 0.001, auc: 0.6739282025, acc: 0.6363636364, std: 0.0209766865 },
  { model: "XCiT", split: "Test", space: "Attribution", mmd: 0.01509849080, p: 0.002, auc: 0.7396435950, acc: 0.6812500000, std: 0.0319113832 },
];

export const stratified = [
  { model:"Swin", split:"Validation", group:"Finding-positive", space:"Embedding", auc:0.9457, raw:0.001, holm:0.024, significant:true },
  { model:"Swin", split:"Validation", group:"Finding-positive", space:"Output", auc:0.5094, raw:0.532, holm:0.570, significant:false },
  { model:"Swin", split:"Validation", group:"Finding-positive", space:"Attribution", auc:0.5474, raw:0.041, holm:0.287, significant:false },
  { model:"Swin", split:"Validation", group:"No Finding", space:"Embedding", auc:0.9687, raw:0.001, holm:0.024, significant:true },
  { model:"Swin", split:"Validation", group:"No Finding", space:"Output", auc:0.5549, raw:0.242, holm:0.570, significant:false },
  { model:"Swin", split:"Validation", group:"No Finding", space:"Attribution", auc:0.6112, raw:0.003, holm:0.036, significant:true },
  { model:"Swin", split:"Test", group:"Finding-positive", space:"Embedding", auc:0.9856, raw:0.001, holm:0.024, significant:true },
  { model:"Swin", split:"Test", group:"Finding-positive", space:"Output", auc:0.5747, raw:0.016, holm:0.176, significant:false },
  { model:"Swin", split:"Test", group:"Finding-positive", space:"Attribution", auc:0.4981, raw:0.056, holm:0.306, significant:false },
  { model:"Swin", split:"Test", group:"No Finding", space:"Embedding", auc:0.9763, raw:0.001, holm:0.024, significant:true },
  { model:"Swin", split:"Test", group:"No Finding", space:"Output", auc:0.5440, raw:0.080, holm:0.320, significant:false },
  { model:"Swin", split:"Test", group:"No Finding", space:"Attribution", auc:0.6575, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Validation", group:"Finding-positive", space:"Embedding", auc:0.9612, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Validation", group:"Finding-positive", space:"Output", auc:0.6070, raw:0.051, holm:0.306, significant:false },
  { model:"XCiT", split:"Validation", group:"Finding-positive", space:"Attribution", auc:0.5993, raw:0.190, holm:0.570, significant:false },
  { model:"XCiT", split:"Validation", group:"No Finding", space:"Embedding", auc:0.9597, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Validation", group:"No Finding", space:"Output", auc:0.6345, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Validation", group:"No Finding", space:"Attribution", auc:0.7402, raw:0.016, holm:0.176, significant:false },
  { model:"XCiT", split:"Test", group:"Finding-positive", space:"Embedding", auc:0.9679, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Test", group:"Finding-positive", space:"Output", auc:0.7021, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Test", group:"Finding-positive", space:"Attribution", auc:0.7107, raw:0.026, holm:0.225, significant:false },
  { model:"XCiT", split:"Test", group:"No Finding", space:"Embedding", auc:0.9643, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Test", group:"No Finding", space:"Output", auc:0.6499, raw:0.001, holm:0.024, significant:true },
  { model:"XCiT", split:"Test", group:"No Finding", space:"Attribution", auc:0.7098, raw:0.025, holm:0.225, significant:false },
];

export const demographics = [
  { split:"Validation", group:"All", n:580, ap:290, pa:290, auc:0.4688928524, std:0.0262355154 },
  { split:"Validation", group:"Finding-positive", n:171, ap:97, pa:74, auc:0.5184, std:0.0806 },
  { split:"Validation", group:"No Finding", n:409, ap:193, pa:216, auc:0.4721, std:0.0382 },
  { split:"Test", group:"All", n:584, ap:292, pa:292, auc:0.4634, std:0.0172 },
  { split:"Test", group:"Finding-positive", n:172, ap:92, pa:80, auc:0.5046, std:0.0518 },
  { split:"Test", group:"No Finding", n:412, ap:200, pa:212, auc:0.4612, std:0.0269 },
];

export const cohort = [
  { split:"Validation", view:"AP", n:290, positive:97, positiveRate:0.33448, meanAge:42.5793, female:134, male:156 },
  { split:"Validation", view:"PA", n:290, positive:74, positiveRate:0.25517, meanAge:43.5069, female:134, male:156 },
  { split:"Test", view:"AP", n:292, positive:92, positiveRate:0.31507, meanAge:40.1404, female:135, male:157 },
  { split:"Test", view:"PA", n:292, positive:80, positiveRate:0.27397, meanAge:40.5274, female:135, male:157 },
];
