# -*- coding: utf-8 -*-
# Copyright (C) 2015-2016
# Licensed under the CeCILL-v2 licence - see Licence_CeCILL_V2-en.txt
# Author: Johannes Buchner

"""
Dust for SMS
==================================================
based on IRC+10420 ISO-SWS spectrum

"""
from collections import OrderedDict
import numpy as np
from pcigale.data import Database
from . import CreationModule

class ActivateSMSdust(CreationModule):
    """dust template for SMS"""

    parameter_list = OrderedDict([
        ('template', (
            'str',
            "template name"
            "Possible values are: 12801311_sws",
            '12801311_sws'
        )),
        ('fcov', (
            'float',
            "Covering fraction of total at 12um, relative to disk at 510nm. 0.1 to 0.7 is recommended.",
            0.1
        )),
    ])

    def _init_code(self):
        """Get the template set out of the database"""
        name = self.parameters["template"]

        with Database() as base:
            self.template = base.get_ActivateMorNetzer2012Torus(name)
            

    def process(self, sed):
        """Add the AGN contributions

        Parameters
        ----------
        sed: pcigale.sed.SED object
        parameters: dictionary containing the parameters

        """
        sed.add_module(self.name, self.parameters)

        fcov = self.parameters["fcov"]
        l_agn = sed.info['agn.lum5100A']
        l_torus = 2.5 * l_agn * fcov
        sed.add_info('agn.fcov', fcov)
        sed.add_info('agn.lum12um', l_torus, True, unit='W/nm')
        torus_spectrum = l_torus / 12000 * self.template.lumin
        sed.add_contribution('agn.activate_Torus', self.template.wave, torus_spectrum)

# CreationModule to be returned by get_module
Module = ActivateSMSdust
