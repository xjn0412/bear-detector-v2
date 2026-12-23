"""Offline regression cases for COCO and transfer training."""
from pathlib import Path
import json
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from bear.weights import ROOT
sys.path.insert(0, str(ROOT / "tools"))
from coco_audit import audit
from train_transfer import Split, restore_best
from transfer_recipe import choose


class RecipeChecks(unittest.TestCase):
    def test_fixed_resolution_by_default(self):
        from bear.cli import parse
        data = dict(images=[dict(id=i, width=640, height=640) for i in range(64)],
                    annotations=[dict(image_id=i, bbox=[10, 20, 40, 50]) for i in range(64)])
        for size in ("Tiny", "Small", "Large"):
            for recipe in ("auto", "transfer", "coco"):
                with self.subTest(size=size, recipe=recipe):
                    plan = choose(data, "Bear" + size + "Backbone", 64, recipe=recipe)
                    self.assertIs(plan["multiscale"], False)
                    self.assertGreater(plan["mosaic"], 0)
        args = ["train", "data=coco", "recipe=coco"]
        self.assertIsNone(parse(args)[1]["multiscale"])
        self.assertIs(parse(args + ["multiscale=true"])[1]["multiscale"], True)
        self.assertIs(parse(args + ["multiscale=false"])[1]["multiscale"], False)

    def test_invalid_coco_image_and_boxes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = dict(images=[], annotations=[], categories=[dict(id=3,name="test")])
            for i in range(9):
                name = f"{i}.jpg"
                data["images"].append(dict(id=i,file_name=name,width=64,height=64))
                if i != 7:
                    Image.new("RGB", (64,64)).save(root/name)
                data["annotations"].append(dict(id=i,image_id=i,category_id=3,bbox=[2,2,8,8]))
            anns = data["annotations"]
            anns[1]["bbox"] = [0,0,0,4]
            anns[2]["bbox"] = [0,0,float("nan"),4]
            anns[3]["bbox"] = [49,30,30,30]
            anns[4]["category_id"] = 50
            (root/"5.jpg").write_bytes(b"broken")
            data["images"][6]["width"] = 60
            anns.append(dict(id=15,image_id=1,category_id=3,bbox=[3,3,10,10]))
            anns.append(dict(id=16,image_id=900,category_id=3,bbox=[3,3,10,10]))
            result = audit(data,root,data["categories"],"train",root,True,set())
            self.assertEqual([a["id"] for a in result["annotations"]],[0,8])
            report=json.loads((root/"train_scan.json").read_text())
            self.assertEqual((report["skipped"],report["orphan_annotations"]),(7,1))
            with self.assertRaises(ValueError):
                audit(data,root,data["categories"],"val",root,False,set())
            with self.assertRaisesRegex(ValueError,"No usable"):
                audit(dict(data,annotations=[]),root,data["categories"],"val",root,True,set())

    def test_augment_and_unmodified_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = dict(images=[],annotations=[])
            for i in range(5):
                Image.new("RGB",(160,128),(i*32,117,55)).save(root/f"{i}.jpg")
                data["images"].append(dict(id=i,file_name=f"{i}.jpg",width=160,height=128))
                data["annotations"].append(dict(id=i,image_id=i,bbox=[10,10,30,30],category_id=0,
                     iscrowd=0,segmentation=[[10,10,40,10,40,40,10,40]]))
            for split in ["train","val"]:
                (root/(split+".json")).write_text(json.dumps(data))
            plan=choose(data,"BearSmallBackbone",4,recipe="coco")
            plan.update(mosaic=1.,mixup=1.,copy_paste=1.)
            ds=Split(root,root,plan,True)
            ds.strong=ds.mix=True
            for epoch in range(12):
                ds.epoch=epoch
                image,b=ds[0]
                self.assertEqual(image.shape,(640,640,3))
                self.assertTrue(len(b)>1 and np.isfinite(b).all())
                self.assertTrue((b[:,3:]>0).all())
                self.assertTrue((b[:,1:3]+b[:,3:]/2<=1.000001).all())
                self.assertTrue((b[:,1:3]-b[:,3:]/2>=-1e-6).all())
            val=Split(root,root,plan,False)
            self.assertTrue(np.array_equal(val[0][0],val[0][0]))
            self.assertEqual(val[0][1]["file_name"],"0.jpg")

    def test_restore_and_reset(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            model=torch.nn.Linear(3,1)
            opt=torch.optim.AdamW(model.parameters())
            saved=model.weight.detach().clone()
            torch.save(dict(model=model.state_dict()),root/"best.pth")
            model(torch.ones(2,3)).sum().backward()
            opt.step()
            self.assertTrue(opt.state)
            streams=[dict(weight=torch.zeros_like(saved)) for _ in range(2)]
            restore_best(root,model,opt,dict(model.named_parameters()),streams)
            self.assertFalse(opt.state)
            self.assertTrue(torch.equal(model.weight,saved))
            for s in streams:
                self.assertTrue(torch.equal(s['weight'],saved))
