from data_loader import load_data
from custom_cnn import build_custom_cnn
from vgg16 import build_vgg16
from resnet18 import build_resnet18

(x_train,y_train),(x_test,y_test) = load_data()

cnn_model = build_custom_cnn()
vgg_model = build_vgg16()
resnet_model = build_resnet18()

# Train briefly (increase epochs if you want better results)
cnn_model.fit(x_train,y_train,epochs=15,batch_size=64,validation_data=(x_test,y_test))
vgg_model.fit(x_train,y_train,epochs=15,batch_size=64,validation_data=(x_test,y_test))
resnet_model.fit(x_train,y_train,epochs=15,batch_size=64,validation_data=(x_test,y_test))

# Save models
cnn_model.save("../models/custom_cnn.h5")
vgg_model.save("../models/vgg16_scratch.h5")
resnet_model.save("../models/resnet18_scratch.h5")
