#two boxes on one tooth could make the count too high
#class 0 means tooth 11, class 1 means 12 etc. order has to match training
FDI = []
for quadrant in (1, 2, 3, 4):
    for tooth in range(1, 9):
        FDI.append(f"{quadrant}{tooth}")


#gets the class and confidence for each box on this x-ray
def predict_boxes(model, source, imgsz=1024, conf=0.25, agnostic=True):
    result = model.predict(source, imgsz=imgsz, conf=conf, agnostic_nms=agnostic, verbose=False)[0]
    classes = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    boxes = []
    for cls_id, confidence in zip(classes, confidences):
        boxes.append((int(cls_id), float(confidence)))
    return boxes


#keep the most confident box for each code
def detect_map(model, source, imgsz=1024, conf=0.25):
    result = model.predict(source, imgsz=imgsz, conf=conf, agnostic_nms=True, verbose=False)[0]
    best = {}
    classes = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    corners = result.boxes.xyxy.tolist()
    for cls_id, conf_val, box_xyxy in zip(classes, confidences, corners):
        cls_id = int(cls_id)
        if cls_id not in best or conf_val > best[cls_id][0]:
            box = []
            for coordinate in box_xyxy:
                box.append(round(coordinate))
            best[cls_id] = (float(conf_val), box)
    out = []
    for cls_id, (conf_val, box) in sorted(best.items()):
        out.append({"fdi": FDI[cls_id], "conf": round(conf_val, 3), "box": box})
    return out


#if the same code shows up twice keep the one it's more sure of
def dedup_fdi(boxes):
    best = {}
    for cls_id, conf_val in boxes:
        if cls_id not in best or conf_val > best[cls_id]:
            best[cls_id] = conf_val
    return best


#count the remaining boxes since two different teeth can get the same predicted code
def count_teeth(model, source, imgsz=1024, conf=0.25):
    return len(predict_boxes(model, source, imgsz, conf, agnostic=True))


#returns each tooth number once even if it showed up twice
def tooth_codes(model, source, imgsz=1024, conf=0.25):
    return set(dedup_fdi(predict_boxes(model, source, imgsz, conf, agnostic=True)))
